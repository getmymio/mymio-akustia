"""Managed, version-pinned ACE-Step for local synthesis. Never import torch in the host."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
from zipfile import ZipFile

from .ace018_assets import COMMIT, FILES, REVISIONS, VERSION

PROFILES = {"compact": "acestep-v15-turbo", "base": "acestep-v15-base",
            "xl-base": "acestep-v15-xl-base", "xl-sft": "acestep-v15-xl-sft"}
SHARED = ("vae", "Qwen3-Embedding-0.6B")
WORKER = Path(__file__).with_name("ace018_worker.py")
FORMATTER = Path(__file__).with_name("ace018_formatter.py")
FORMAT_MODEL = "acestep-5Hz-lm-0.6B"
TORCH = ("torch==2.8.0", "torchaudio==2.8.0")
DEPENDENCIES = ("transformers==4.57.6", "diffusers==0.37.1", "numpy==2.2.6", "scipy==1.16.3",
                "soundfile==0.13.1", "loguru==0.7.3", "einops==0.8.1", "accelerate==1.12.0",
                "vector-quantize-pytorch==1.27.15", "pytorch-wavelets==1.3.0", "PyWavelets==1.9.0",
                "setuptools==71.1.0", "safetensors==0.8.0", "pyyaml", "toml", "diskcache")


def root(engine):
    return engine.runtime / "ace018"


def interpreter(home, device):
    return home / device / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def weights(profile):
    from .adapters import Weight

    return [Weight(name, size, sha) for name, (size, sha) in FILES.items()
            if name.partition("/")[0] in (*SHARED, PROFILES[profile])]


def formatter_weights():
    from .adapters import Weight

    return [Weight(name, size, sha) for name, (size, sha) in FILES.items()
            if name.startswith(FORMAT_MODEL + "/")]


def formatter_device(engine):
    # The CUDA environment also includes the CPU operations used by the formatter.
    return next((name for name in ("cpu", "cuda") if runtime_ready(root(engine), name)), None)


def missing_formatter_files(engine, *, before_use=False):
    from .adapters import _pinned_asset_ready

    home = root(engine)
    stamps = {}
    if not before_use:
        try:
            saved = json.loads((home / "formatter-ready.json").read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("revision") == REVISIONS[FORMAT_MODEL]:
                stamps = saved["files"] if isinstance(saved.get("files"), dict) else {}
        except (OSError, ValueError):
            pass
    missing = []
    for weight in formatter_weights():
        path = home / "checkpoints" / weight.name
        clock = _asset_clock(path)
        if clock and clock[0] == weight.size and stamps.get(weight.name) == clock:
            continue
        if not _pinned_asset_ready(path, weight):
            missing.append(weight)
    return missing


def formatter_available(engine):
    return bool(FORMATTER.is_file() and formatter_device(engine) and not missing_formatter_files(engine))


def install_formatter(engine, report, stop):
    from .adapters import _download

    home = root(engine)
    for item in missing_formatter_files(engine, before_use=True):
        _download(asset_url(item.name), home / "checkpoints" / item.name,
                  item, report, stop, "the music prompt formatter")
    # Keep catalogue requests fast without skipping digest checks at inference.
    receipt = {"revision": REVISIONS[FORMAT_MODEL], "files": {
        item.name: _asset_clock(home / "checkpoints" / item.name) for item in formatter_weights()}}
    with tempfile.TemporaryDirectory(dir=home) as work:
        pending = Path(work) / "formatter-ready.json"
        pending.write_text(json.dumps(receipt), encoding="utf-8")
        pending.replace(home / pending.name)


def format_caption(engine, prompt, lyrics, musical, stop, *, rewrite_mode="ace_format"):
    """Run a single local music LM task, releasing memory before diffusion."""
    from .adapters import WorkerFailure, _run, _check_cancel, has_sung_words
    from .conditioning import (_normalize_metadata, _normalize_lyrics, _prompt_metadata,
                               _descriptor_tags, prompt_tips)

    workflow = musical.get("_workflow", "music")
    expand = (rewrite_mode == "ace_expand" and workflow != "vocal2bgm"
              and lyrics.strip().casefold() != "[instrumental]")
    lyrics_only = expand and musical.get("_lyrics_only") is True
    seed = musical.get("_rewrite_seed", 17)

    _check_cancel(stop)
    if not formatter_available(engine) or missing_formatter_files(engine, before_use=True):
        return None
    home = root(engine)
    device = formatter_device(engine)
    fields = {"bpm": "bpm", "key_scale": "keyscale", "time_signature": "timesignature",
              "duration_seconds": "duration", "language": "language"}
    typed = _prompt_metadata(prompt)
    locked = {**typed, **_normalize_metadata(musical, strict=False)}
    metadata = {native: locked[field] for field, native in fields.items() if field in locked}
    if "timesignature" in metadata:
        metadata["timesignature"] = str(metadata["timesignature"]).partition("/")[0]
    # Empty text means "instrumental" to the upstream formatter. Use a temporary
    # outline when vocals are intended but the user has not written the words yet.
    context = _normalize_lyrics(lyrics) if expand else lyrics
    if len(context) > 6000:
        context = lyrics
    if not expand and not lyrics.strip():
        context = "\n".join(locked.get("sections") or ("[Verse]", "[Chorus]"))
    request = {"caption": prompt, "lyrics": context, "user_metadata": metadata, "seed": seed,
               "rewrite_mode": "ace_lyrics" if lyrics_only else "ace_expand" if expand else "ace_format",
               "workflow": workflow,
               "sections": locked.get("sections", [])}
    env = environment(engine, device)
    env.update(PYTHONHASHSEED="0", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory(prefix="ace-format-", dir=home) as work:
        source, output = Path(work) / "brief.json", Path(work) / "caption.json"
        source.write_text(json.dumps(request, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        command = [str(interpreter(home, device)), str(FORMATTER.resolve()), "--checkpoints",
                   str(home / "checkpoints"), "--request", str(source), "--output", str(output)]
        try:
            with engine.music_slot(stop):
                _run(command, cwd=home, env=env, stop=stop,
                     label="Writing lyrics" if lyrics_only else "Music prompt improvement",
                     timeout=570 if expand else 150)
        except WorkerFailure as exc:
            if exc.reason == "timeout":
                raise
            code = re.search(r"(?m)^ACE018_FORMAT_ERROR (\w+)", exc.diagnostic_tail or "")
            if not code:
                raise
            kind = code[1]
            if kind == "memory":
                message, reason = "Free some memory before retrying, or supply your own lyrics.", "memory"
            elif kind in {"load_failed", "runtime_missing", "model_missing"}:
                message, reason = "Repair prompt improvement in music setup and retry.", "dependency"
            elif kind == "io":
                message, reason = "Check free space and access to Akustia's working folder.", "io"
            elif expand:
                message, reason = "Could not finish the lyrics. Simplify the description or supply your own lyrics.", "lyrics_invalid"
            else:
                message, reason = "Could not improve the description. Try a shorter prompt.", "format_invalid"
            raise WorkerFailure(message, reason, exc.returncode, code[0]) from exc
        _check_cancel(stop)
        if not output.is_file() or output.stat().st_size > 65536:
            return None
        result = json.loads(output.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        return None
    caption = prompt if lyrics_only else result.get("caption")
    if not isinstance(caption, str) or not caption.strip() or (not lyrics_only and len(caption) > 1200):
        return None
    # A manual preview may replace the entire text field. Carry forward musical
    # values written in prose even when the model put them only in metadata.
    hints = _prompt_metadata(caption)
    for field in (() if lyrics_only else ("bpm", "key_scale", "time_signature")):
        if field in locked and field in hints and hints[field] != locked[field]:
            return None
        if field in typed and hints.get(field) != locked[field]:
            text = str(locked[field]) + (" BPM" if field == "bpm" else "")
            caption = text + ", " + caption
    if not lyrics_only and len(caption) > 1200:
        return None
    # The song clock and language remain under user control. Only suggest
    # tempo, tonality and meter when those values are absent from the brief.
    suggestions = _normalize_metadata({key: result.get(fields[key]) for key in ("bpm", "key_scale", "time_signature")
                                       if key not in locked}, strict=False)
    native_tags = result.get("tags")
    genres = _descriptor_tags(native_tags) if isinstance(native_tags, list) else []
    # ACE conditions the audio model on the caption, not a separate genre array.
    # Make sure extra native style cues actually reach diffusion.
    if expand:
        for tag in genres[:5]:
            if tag.casefold() not in caption.casefold() and len(caption) + len(tag) + 2 <= 1200:
                caption = caption.rstrip(" .") + ", " + tag
    tags = _descriptor_tags([*genres, *re.split(r"[,;\n]|[.]\s+|\s+(?:with|featuring)\s+", caption)])
    response = {"caption": caption.strip(), "tags": tags, "suggested_metadata": suggestions,
                "provider": {"kind": "ace_expand" if expand else "ace_format",
                             "runner": VERSION, "device": "cpu", "seed": seed}}
    if expand:
        words = result.get("lyrics")
        if not isinstance(words, str) or len(words) > 6000 or not has_sung_words(words):
            return None
        words = _normalize_lyrics(words)
        if len(words) > 6000 or any(token in words for token in ("<|", "<think>", "</think>", "\x00")):
            return None
        response["lyrics"] = words
        if lyrics_only and "language" not in locked:
            suggestions.update(_normalize_metadata({"language": result.get("language")}, strict=False))
    response["prompt_tips"] = prompt_tips(caption, response.get("lyrics", lyrics), locked.get("duration_seconds"))
    return response


def asset_url(relative):
    if relative == "source.zip":
        return f"https://codeload.github.com/ACE-Music/ACE-Step-1.5/zip/{COMMIT}"
    folder, _, name = relative.partition("/")
    repo = folder if folder in REVISIONS else "Ace-Step1.5"
    file = name if repo == folder else relative
    org = "ACE-Music" if repo == FORMAT_MODEL else "ACE-Step"
    return f"https://huggingface.co/{org}/{repo}/resolve/{REVISIONS[repo]}/{file}"


def runtime_stamp(device):
    return hashlib.sha256(repr((COMMIT, device, TORCH, DEPENDENCIES)).encode()).hexdigest()


def runtime_ready(home, device):
    try:
        return ((home / "source/acestep/inference.py").is_file()
                and (home / "source/REVISION").read_text(encoding="ascii") == COMMIT
                and interpreter(home, device).is_file()
                and (home / device / "ready").read_text(encoding="ascii") == runtime_stamp(device))
    except (OSError, ValueError):
        return False


def capabilities(profile):
    return {"default_guidance": 1.0 if profile == "compact" else 5.0,
            "default_steps": {"compact": 8, "xl-sft": 50}.get(profile, 32),
            "max_steps": 8 if profile == "compact" else 100,
            "guidance": profile != "compact", "solvers": ["euler", "heun"],
            "native_accompaniment": profile in {"base", "xl-base"}, "cover_preserve": True}


def identity(engine, profile, device):
    from .adapters import _file_identity

    return {"runner": VERSION, "revision": COMMIT, "profile": profile, "device": device,
            "worker": _file_identity(WORKER), "runtime": runtime_stamp(device),
            "weights": {w.name: w.sha256 for w in weights(profile)}}


def _asset_clock(path):
    try:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    except OSError:
        return None


def catalog(engine, identifier, profile, device, label, *, before_render=False):
    from .adapters import _cuda_available, _pinned_asset_ready

    home = root(engine)
    devices = ["cpu", "cuda"] if _cuda_available() else ["cpu"]
    supported = (3, 11) <= sys.version_info[:2] < (3, 13)
    available = runtime_ready(home, device)
    # Avoid reading tens of gigabytes every time the setup screen opens.
    # Before synthesis check the selected files against their pinned hashes.
    receipt = engine._settings(identifier).get("verification") or {}
    stamps = receipt.get("files", {}) if isinstance(receipt, dict) else {}
    missing = []
    for weight in weights(profile):
        path = home / "checkpoints" / weight.name
        clock = _asset_clock(path)
        if (not before_render and clock and clock[0] == weight.size
                and isinstance(stamps, dict) and stamps.get(weight.name) == clock
                and receipt.get("revision") == COMMIT):
            continue
        if not _pinned_asset_ready(path, weight):
            missing.append(weight)
    code = home / "checkpoints" / PROFILES[profile]
    available = available and (code / "configuration_acestep_v15.py").is_file() and any(code.glob("modeling_*.py"))
    ready = available and not missing and device in devices
    size = round(sum(w.size for w in missing) / 1e9, 2)
    if ready:
        message = f"Ready on {device.upper()}."
    elif not supported:
        message = "Music setup requires Python 3.11 or 3.12. Repair the desktop runtime."
    elif device not in devices:
        message = "Choose CPU in music setup. The selected graphics device is unavailable."
    else:
        message = "Set up the updated local music engine. Previous compact files use a different format."
    limits = {d: 180 if d == "cpu" else 240 for d in devices}
    # Setup verifies files. Only a successful generation verifies synthesis.
    workflows = engine._ace_workflow_checks(profile, device, {"version": VERSION}) if ready else []
    return {"id": identifier, "label": label, "ready": ready, "message": message, "profile": profile,
            "runtime_ready": available, "model_ready": not missing, "device": device, "devices": devices,
            "can_setup": supported, "download_gb": size,
            "download_size_label": f"{size:g} GB of missing weights" + ("" if available else " plus PyTorch audio libraries"),
            "ace_version": VERSION, "validation": "verified" if workflows else "pending",
            "workflow_checks": workflows,
            "capabilities": {**capabilities(profile), "duration_limits": limits, "max_seconds": limits.get(device, 180)}}


def preferred_profile(engine, complete=False, device=None):
    """Use the highest-capacity installed profile unless the user picked one."""
    from .adapters import ACE_PROFILE_ENGINES

    home = root(engine)
    for profile in ("xl-base", "base", "xl-sft", "compact"):
        if complete and not capabilities(profile)["native_accompaniment"]:
            continue
        selected = engine._device(ACE_PROFILE_ENGINES[profile], device)
        folder = home / "checkpoints" / PROFILES[profile]
        if (runtime_ready(home, selected) and (folder / "configuration_acestep_v15.py").is_file()
                and any(folder.glob("modeling_*.py"))
                and all((clock := _asset_clock(home / "checkpoints" / w.name)) and clock[0] == w.size
                        for w in weights(profile))):
            return profile
    return "base" if complete else "compact"


def generation_controls(spec, selected):
    """Validate the same native options at queue time and in the separate worker."""
    from .ace018_worker import _generation_controls
    from .conditioning import TUNING
    from .music_transform import MORPH_CONTROLS

    cover = spec.get("kind") in {"cover", "mashup"}
    fields = TUNING | MORPH_CONTROLS if cover else TUNING
    request = {key: spec[key] for key in fields if key in spec}
    request.update(inference_steps=selected["steps"], guidance_scale=selected["guidance_scale"],
                   solver=selected["solver"], caption=spec.get("prompt") or "",
                   lyrics="[Instrumental]" if spec.get("instrumental") else spec.get("lyrics") or "")
    resolved = _generation_controls(request, selected["checkpoint"], "cover" if cover else "text2music",
                                    spec.get("seed") or 0)
    # The transform adapter sets source strength after rounding to an actual step.
    for name in ("audio_cover_strength", "inference_steps", "guidance_scale", "sampler_mode"):
        resolved.pop(name, None)
    if spec.get("seed") is None:
        resolved.pop("retake_seed", None)
    return resolved


def select(engine, spec, complete):
    from .adapters import ACE_PROFILE_ENGINES

    profile = spec.get("music_profile") or preferred_profile(engine, complete, spec.get("device"))
    if profile not in PROFILES:
        raise ValueError("Choose an installed music model.")
    options = capabilities(profile)
    if complete and not options["native_accompaniment"]:
        raise ValueError("Native accompaniment requires a Base model. Choose Complete arrangement in setup.")
    device = engine._device(ACE_PROFILE_ENGINES[profile], spec.get("device"))
    steps = spec.get("steps")
    if steps is None:
        steps = options["default_steps"]
    guidance = spec.get("guidance_scale")
    if guidance is None:
        guidance = options["default_guidance"]
    solver = spec.get("solver") or "euler"
    if solver == "dpm3m":  # Previous project files used the native CLI's solver.
        solver = "euler"
    if type(steps) is not int or not 1 <= steps <= options["max_steps"]:
        raise ValueError(f"Choose 1 to {options['max_steps']} generation steps for this music profile.")
    if type(guidance) not in (int, float) or not 1 <= guidance <= 10:
        raise ValueError("Choose guidance between 1 and 10.")
    if solver not in options["solvers"]:
        raise ValueError("Choose Euler or Heun for this render.")
    controls = generation_controls(spec, {"steps": steps, "guidance_scale": guidance, "solver": solver,
                                          "checkpoint": PROFILES[profile]})
    engine._require(ACE_PROFILE_ENGINES[profile], device)
    fingerprint = identity(engine, profile, device)
    return {"profile": profile, "checkpoint": PROFILES[profile], "device": device,
            "runner": VERSION, "ace_version": VERSION, "revision": COMMIT,
            "controls": {k: v for k, v in controls.items() if not k.startswith("flow_edit_source_")},
            "steps": steps, "guidance_scale": guidance if options["guidance"] else 1.0,
            "requested_guidance": guidance, "solver": solver, "requested_solver": spec.get("solver") or solver,
            "requested_device": spec.get("device") or device, "max_seconds": 180 if device == "cpu" else 240,
            "weights_sha256": hashlib.sha256(json.dumps(fingerprint["weights"], sort_keys=True).encode()).hexdigest(),
            "support_weights": fingerprint["weights"], "runner_assets": [fingerprint["worker"], fingerprint["runtime"]]}


def extract_source(home):
    """Only import the upstream package, never executable code from checkpoint repositories."""
    prefix = f"ACE-Step-1.5-{COMMIT}/"
    source = home / "source"
    with tempfile.TemporaryDirectory(dir=home) as temporary, ZipFile(home / "source.zip") as archive:
        extracted = Path(temporary) / "tree"
        for item in archive.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):
                continue
            rel = PurePosixPath(item.filename[len(prefix):])
            if not rel.parts or rel.parts[0] not in ("acestep", "LICENSE") or ".." in rel.parts:
                continue
            path = extracted.joinpath(*rel.parts)
            if not path.resolve().is_relative_to(extracted.resolve()):
                raise ValueError("Invalid music runtime archive.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as stream, path.open("wb") as out:
                shutil.copyfileobj(stream, out)
        if not (extracted / "acestep/inference.py").is_file():
            raise RuntimeError("The official music runtime archive is incomplete.")
        (extracted / "REVISION").write_text(COMMIT, encoding="ascii")
        previous = Path(temporary) / "previous"
        if source.exists():
            source.rename(previous)
        try:
            extracted.rename(source)
        except OSError:
            if previous.exists():
                previous.rename(source)
            raise


def sync_code(home, profile):
    model = PROFILES[profile]
    folder = model.removeprefix("acestep-v15-").replace("-", "_")
    target = home / "checkpoints" / model
    for path in (home / "source/acestep/models" / folder).glob("*.py"):
        if path.name != "__init__.py":
            shutil.copyfile(path, target / path.name)


def environment(engine, device):
    env = engine._python_env("ace018", device)
    env.update(PYTHONPATH=str(root(engine) / "source"), PYTHONDONTWRITEBYTECODE="1",
               HF_MODULES_CACHE=str(root(engine) / "modules"), TOKENIZERS_PARALLELISM="false")
    return env


def prepare_runtime(engine, device, report, stop):
    from .adapters import _run, _download, Weight, _cuda_available

    if device not in {"cpu", "cuda"} or device == "cuda" and not _cuda_available():
        raise RuntimeError("Choose CPU. This graphics device cannot run the local music engine.")
    home = root(engine)
    home.mkdir(parents=True, exist_ok=True)
    env = engine._base_env()
    archive = Weight("source.zip", *FILES["source.zip"])
    _download(asset_url(archive.name), home / archive.name, archive, report, stop, "the music engine")
    python = interpreter(home, device)
    if runtime_ready(home, device):
        return
    extract_source(home)
    if not python.is_file():
        _run([os.environ.get("AKUSTIA_PYTHON", sys.executable), "-m", "venv", str(home / device)],
             cwd=home, env=env, stop=stop, label="Isolated music environment", timeout=300)
    report("setup", None, "Installing the music engine and audio libraries")
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/" +
                                                 ("cu128" if device == "cuda" else "cpu")]
    _run([*pip, *index, *TORCH], cwd=home, env=env, stop=stop, label="Music tensor libraries")
    _run([*pip, *DEPENDENCIES], cwd=home, env=env, stop=stop, label="Music inference libraries")
    _run([str(python), "-c", "from acestep.handler import AceStepHandler; from acestep.inference import generate_music"],
         cwd=home, env=environment(engine, device), stop=stop, label="Music engine verification", timeout=150)
    (home / device / "ready").write_text(runtime_stamp(device), encoding="ascii")


def install(engine, profile, device, report, stop):
    from .adapters import _download

    home = root(engine)
    prepare_runtime(engine, device, report, stop)
    for weight in weights(profile):
        _download(asset_url(weight.name), home / "checkpoints" / weight.name,
                  weight, report, stop, "the selected music files")
    sync_code(home, profile)
    return {**identity(engine, profile, device),
            "files": {w.name: _asset_clock(home / "checkpoints" / w.name) for w in weights(profile)}}


def render(engine, selected, request, output, report, stop, *, source=None, reference=None, start=0):
    from .adapters import _run, WorkerFailure

    home = root(engine)
    device = selected["device"]
    command = [str(interpreter(home, device)), str(WORKER.resolve()), "--checkpoints", str(home / "checkpoints"),
               "--model", selected["checkpoint"], "--device", device, "--request", str(request.resolve()),
               "--output", str(output.resolve())]
    if source:
        command.extend(["--src-audio", str(Path(source).resolve(strict=True))])
    if reference:
        command.extend(["--ref-audio", str(Path(reference).resolve(strict=True))])
    # The upstream 10-minute GPU timeout can interrupt a healthy CPU render.
    # Keep a bounded deadline, scaled for the much larger model and extra passes.
    hours = 4
    if device == "cpu":
        hours = 12 if selected["profile"].startswith("xl-") else 4
        if selected["steps"] > 48 or selected["solver"] == "heun" or (selected.get("controls") or {}).get("flow_edit_morph"):
            hours *= 2
    env = environment(engine, device)
    env["ACESTEP_GENERATION_TIMEOUT"] = str(hours * 3600)
    last = start
    failure = None
    schedule = {}

    def update(line):
        nonlocal last, failure
        if line.startswith("ACE018_ERROR "):
            failure = line[13:].strip()[:250]
        if match := re.fullmatch(r"ACE018_SCHEDULE (\d{1,3}) (\d{1,3})", line.strip()):
            remaining, conditioned = map(int, match.groups())
            if 0 <= conditioned <= remaining <= selected["steps"] and remaining:
                schedule.update(effective_steps=remaining, effective_source_strength=conditioned / remaining)
                return True
            return False
        if line.startswith("ACE018_DENOISE"):
            return True
        if not line.startswith("ACE018_PROGRESS "):
            return False
        raw = line[16:].strip()
        if raw.isdecimal():
            percent = start + round(min(100, int(raw)) * (98 - start) / 100)
            if percent > last:
                last = percent
                report("synthesis", last, "Loading music models" if int(raw) < 48 else "Rendering the performance")
                return True
        return False

    try:
        with engine.music_slot(stop):
            _run(command, cwd=home, env=env, stop=stop, label="Local music generation",
                 timeout=(hours + 1) * 3600, progress_timeout=1800, observe=update)
    except WorkerFailure as exc:
        if failure:
            raise WorkerFailure(failure, exc.reason, exc.returncode, exc.diagnostic_tail) from exc
        raise
    return schedule
