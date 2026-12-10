"""Private local runtimes for Akustia's music, separation and vocal conversion."""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import ntpath
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import wave
import zipfile

from . import pitch_shift, vocal_split


Report = Callable[[str, int | None, str], None]

ACE_RELEASE_ROOT = "https://github.com/getmymio/mymio-akustia/releases"
ACE_ARCHIVE = "akustia-ace-windows-x64.zip"
ACE_REVISION = "666ac70204440867d8c01ba4b119cc79c95b370a"
ACE_CONTEXT_SECONDS = 20
ACE_VOCAL_CONTEXT_SECONDS = 30
VOCAL_LANGUAGES = {
    "en": "English", "pl": "Polish", "de": "German", "fr": "French",
    "it": "Italian", "sv": "Swedish", "es": "Spanish",
}
SEED_COMMIT = "51383efd921027683c89e5348211d93ff12ac2a8"
SEED_SOURCE = f"https://codeload.github.com/Plachtaa/seed-vc/zip/{SEED_COMMIT}"
SEED_ARCHIVE_SIZE = 49003480
SEED_ARCHIVE_SHA = "72a27a1d20efec1489041eac2854e3e1c9c23d650ac15900821ad3ab367f0290"
SEED_REVISION = "257283f9f41585055e8f858fba4fd044e5caed6e"
SEED_CHECKPOINT = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
# The pinned Seed-VC V1 and streaming V2 entry points use the first 25 seconds.
SEED_REFERENCE_MAX_SECONDS = 25
SEED_CONFIG = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
SEPARATION_ENGINE = "bs-roformer"
FRCRN_ENGINE = "frcrn"
CLEANUP_ENGINE = "mossformer-cleanup"
DEREVERB_ENGINE = "mel-band-dereverb"
ENHANCEMENT_ENGINE = "mossformer-se"
DEFAULT_RESTORATION = "mossformer-sr"
RESTORATION_ENGINES = {"apollo": "Fast restoration", DEFAULT_RESTORATION: "Balanced restoration", "storm": "Slow restoration"}
ROFORMER_VERSION = "v0.1.0"
ROFORMER_REPO = "chenmozhijin/BSRoformer.cpp"
ROFORMER_REVISION = "9bc935c477c22b89972374eca096a6311405350c"
ROFORMER_CONFIG_REVISION = "a939b38dcf606c6e444aadacd133ef741e4df507"
ACCENT_ENGINE = "seed-vc-accent"
STAGES = {pitch_shift.ENGINE: "Vocal pitch", vocal_split.ENGINE: "Singer analysis", "ace-step": "Music generation", SEPARATION_ENGINE: "Vocal separation", FRCRN_ENGINE: "FRCRN vocal cleanup",
          CLEANUP_ENGINE: "Stereo de-reverb and MossFormer2 vocal cleanup",
          DEREVERB_ENGINE: "Stereo Mel-Band de-reverb", ENHANCEMENT_ENGINE: "MossFormer2 SE denoising",
          **RESTORATION_ENGINES,
          "seed-vc": "Singing voice conversion",
          ACCENT_ENGINE: "Seed-VC V2 Polish accent conversion"}
PYTHON_OVERRIDES = {"seed-vc": "AKUSTIA_SEED_VC_PYTHON", FRCRN_ENGINE: "AKUSTIA_FRCRN_PYTHON",
                    ACCENT_ENGINE: "AKUSTIA_SEED_VC_PYTHON"}
PYTORCH_DISTRIBUTIONS = {"cpu": ("2.8.0", "0.23.0", "cpu"), "cuda": ("2.4.0", "0.19.0", "cu124")}


@dataclass(frozen=True)
class Weight:
    name: str
    size: int
    sha256: str


ROFORMER_MODEL = Weight("viperx-317-fp16.gguf", 320092768,
                        "82ebeb046148b7796fab51dc9c1bc214332fcb9f60bce4de30f8a48a8e809e5d")
ROFORMER_CHECKPOINT = Weight("model_bs_roformer_ep_317_sdr_12.9755.ckpt", 639331213,
                             "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa")
ROFORMER_CONFIG = Weight("model_bs_roformer_ep_317_sdr_12.9755.yaml", 1881,
                         "42e5635ceab7287b83d9591c9880966f0b61cff26a0a40a29d236bacb32e5f2c")
ROFORMER_CONVERTER = Weight("convert_to_gguf.py", 24067,
                            "9e338fcec8a620f7f392e4ac6de993e975a18cfecace86abde02d369ef7bea2d")
MEL_REPOSITORY = "anvuew/dereverb_mel_band_roformer"
MEL_REVISION = "cef05ad2b5b3145ea5c149d3ad5d1f8439b34d06"
MEL_CHECKPOINT = Weight("dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt", 913107578,
                        "0db8f1b41c00cead1112e967262a12802fd32e76c0c3a8eb207e772bae25d07b")
MEL_CONFIG = Weight("dereverb_mel_band_roformer_anvuew.yaml", 1846,
                    "66963a9d60756076506a230b4e503c553a3beb7b4e9a10e6bcc73dee9dbd4866")
MEL_MODEL = Weight("anvuew-mel-less-stereo-fp16.gguf", 457008704,
                   "e7471755295f1221af33fa55472859cf0b8601bf534617857d026e750b96ba8f")
ROFORMER_RELEASES = {
    ("Windows", "x64", "cpu"): Weight("BSRoformer-windows-x64-msvc.zip", 671031,
                                      "e002811d56605bce6a51c275cf8f9ba447a3707771289ea6fbcca7f4d3e9ba1f"),
    ("Windows", "x64", "vulkan"): Weight("BSRoformer-windows-vulkan.zip", 22779026,
                                         "a47653911eb17f68e65bce15aed6c4f1bd277a5fbd48293c4e54f0b005b869a7"),
    ("Linux", "x64", "cpu"): Weight("BSRoformer-linux-x64-cpu.tar.xz", 640204,
                                    "bc0f20237b9ed263582ebd0844dfc7dbb61309a67c31f4a8d7ba156e21292c77"),
    ("Linux", "x64", "vulkan"): Weight("BSRoformer-linux-vulkan.tar.xz", 5900692,
                                       "bee2e9b5dd322b8d4fe1081583ce41709c2c1341550bbb557073c1216fef3e85"),
    ("Linux", "arm64", "cpu"): Weight("BSRoformer-linux-arm64-cpu.tar.xz", 583476,
                                      "f77537a1b990d1d48036bc2c8ce8c354530ba2476903ec6177ed0d1fd60079ea"),
    ("Darwin", "x64", "cpu"): Weight("BSRoformer-macos-x64.tar.xz", 780976,
                                     "9672c9c10128df822395fb7ef2a1a52f5ed7becbae2af349351a38a1af333379"),
    ("Darwin", "arm64", "cpu"): Weight("BSRoformer-macos-arm64.tar.xz", 636996,
                                       "d0fc45181d31dcceea99c3828378f4a7376e52e7fdbc43e29a07e806785b4c9a"),
}
FRCRN_REVISION = "3766e6a64b0d8cb58f08d913d617bf129f11ed53"
FRCRN_REPOSITORY = "alibabasglab/FRCRN_SE_16K"
FRCRN_MODEL = Weight("last_best_checkpoint.pt", 161053751,
                      "b22256adbb91b68cf5a3db8f6657a4fb17066eecd5f069803e59c186c1cf3ebb")
FRCRN_SOURCE = ("https://raw.githubusercontent.com/modelscope/ClearerVoice-Studio/"
                 "6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61/clearvoice/clearvoice/models/frcrn_se/")
FRCRN_MODULES = (
    Weight("__init__.py", 46, "d49ee4c5338707963a9b4ac4689fc1fa5064c560d943dafbe183e066db236dc8"),
    Weight("frcrn.py", 10685, "17f83883f0a3ce2dc5498cbc58e65aedafeba37ec2da221fec01f773e67b4603"),
    Weight("conv_stft.py", 12734, "683ead65ab66688dfcd7a595d7235cda391a1428e7121d7ed06adca4b2494953"),
    Weight("complex_nn.py", 17953, "3dcda8502c6d588493a59dcb0910624a088be3e1c8b82b9d4b9408e1c5f3b5cb"),
    Weight("se_layer.py", 3315, "265384bdcf473b4f96e8fe166ff76b52a8fd12cc809da7da38c76a18862c68c0"),
    Weight("unet.py", 18933, "45bbfe65da07f49a529b4ca23b7e01bceb477efce7aa07c6fa8968ebccb9431e"),
)
FRCRN_RATE = 16000


# The exact public GGUFs at ACE_REVISION. The bundled tokenizer, DiT metadata and
# VAE are paired with these weights, so setup never downloads an entire repo.
ACE_WEIGHTS = (
    Weight("Qwen3-Embedding-0.6B-Q8_0.gguf", 784144960, "972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321"),
    Weight("acestep-5Hz-lm-0.6B-Q8_0.gguf", 709846656, "bdaf9e292d4470f31c19cafeaca1b74936a114667e3a85e5d33b65247e9908ec"),
    Weight("acestep-v15-turbo-Q4_K_M.gguf", 1445710272, "55b4d8514850f3d0f82536f37e99673aaf48df802b5ae5b153eea32a2e2daa5e"),
    Weight("vae-BF16.gguf", 337420928, "0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8"),
)
SEED_WEIGHTS = (
    Weight(SEED_CHECKPOINT, 820865494, "42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684"),
    Weight(SEED_CONFIG, 2408, "ff86f343b08c2def405f075022eeb10dafba23c4eda36d151010f4ca6d7a1a0a"),
)
SEED_DEPENDENCIES = (
    ("lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d", "checkpoints", (
        Weight("rmvpe.pt", 181184272, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    )),
    ("funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede", "checkpoints", (
        Weight("campplus_cn_common.bin", 28036335, "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"),
    )),
    ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", "checkpoints/hf_cache", (
        Weight("config.json", 1967, "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"),
        Weight("model.safetensors", 966995080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
        Weight("preprocessor_config.json", 184990, "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
    )),
    ("nvidia/bigvgan_v2_44khz_128band_512x", "95a9d1dcb12906c03edd938d77b9333d6ded7dfb", "checkpoints/hf_cache", (
        Weight("config.json", 1403, "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb"),
        Weight("bigvgan_generator.pt", 489041291, "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357"),
    )),
)
SEED_PACKAGES = (
    "numpy==1.26.4", "scipy==1.13.1", "librosa==0.10.2", "huggingface-hub==0.32.4",
    "munch==4.0.0", "einops==0.8.0", "descript-audio-codec==1.0.0",
    "transformers==4.46.3", "soundfile==0.12.1", "pyyaml==6.0.2",
)
SEED_ACCENT_PACKAGES = ("hydra-core==1.3.2", "omegaconf==2.3.0", "pydub==0.25.1")
SEED_ACCENT_ASSETS = (
    ("Plachta/Seed-VC", SEED_REVISION, "voice-conversion", (
        Weight("v2/cfm_small.pth", 353349694, "73ae18615dc8cb01710086629973198226dedc63ebeaab0aee17863d767b3474"),
        Weight("v2/ar_base.pth", 358846893, "42e2afabf97e5d856580af1f81a9705423b4fb21bb9475cece9925b62355cc5c"),
    )),
    ("Plachta/ASTRAL-quantization", "4a2e9679f76eb03753adc8c503e3c23bb9c22f26", "astral", (
        Weight("bsq32/bsq32_light.pth", 78156693, "b01d6ba14a7af57ecc02b3eb5897a7e2abdaefab06b3f218d6709dc98b0e83a3"),
        Weight("bsq2048/bsq2048_light.pth", 78181599, "d7953115a60609c72a50bc79e88aa7248ffd4444b3912f89e8375ec1c6485fc6"),
    )),
    ("facebook/hubert-large-ll60k", "ff022d095678a2995f3c49bab18a96a9e553f782", "hubert", (
        Weight("config.json", 1600, "52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16"),
        Weight("preprocessor_config.json", 212, "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"),
        Weight("pytorch_model.bin", 1261920069, "45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0"),
    )),
    ("nvidia/bigvgan_v2_22khz_80band_256x", "633ff708ed5b74903e86ff1298cf4a98e921c513", "vocoder", (
        Weight("config.json", 1405, "88a1f47acf747db0b21e97a389d838566147f7a5464583ff5c8d819d870f03ee"),
        Weight("bigvgan_generator.pt", 449228171, "e95ba25972d3de0628d99cd156e9315a9c018899bf739988959ebe3544080ced"),
    )),
    ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", "tokenizer", (
        Weight("config.json", 1967, "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"),
        Weight("tokenizer_config.json", 282683, "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce"),
        Weight("tokenizer.json", 2480466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
        Weight("special_tokens_map.json", 2194, "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691"),
        Weight("added_tokens.json", 34604, "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1"),
        Weight("merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6"),
        Weight("vocab.json", 835550, "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9"),
        Weight("normalizer.json", 52666, "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"),
    )),
    (SEED_DEPENDENCIES[1][0], SEED_DEPENDENCIES[1][1], "speaker", SEED_DEPENDENCIES[1][3]),
)

# The pinned upstream CLI hardcodes FP16 for the Whisper encoder. Its CPU
# kernels are substantially slower in FP16. Keep the upstream source intact
# and apply the precision override only in the isolated CPU subprocess.
SEED_CPU_ENTRY = """
import os
import runpy

import torch
from transformers import WhisperModel

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
load_whisper = WhisperModel.from_pretrained


def load_cpu_whisper(*args, **kwargs):
    kwargs['torch_dtype'] = torch.float32
    return load_whisper(*args, **kwargs)


WhisperModel.from_pretrained = staticmethod(load_cpu_whisper)
torch.backends.mps.is_available = lambda: False
runpy.run_path('inference.py', run_name='__main__')
"""
SEED_ACCENT_ENTRY = """
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

# Load upstream code only from the pinned installation used as the working directory.
sys.path.insert(0, os.getcwd())
from modules.v2 import vc_wrapper

root, source, reference, output, device_name, seed = sys.argv[1:]
root = Path(root)
device = torch.device(device_name)
torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
torch.manual_seed(int(seed))
dtype = torch.float32

config = OmegaConf.load('configs/v2/vc_wrapper.yaml')
for name in ('content_extractor_narrow', 'content_extractor_wide'):
    config[name].tokenizer_name = str(root / 'tokenizer')
    config[name].ssl_model_name = str(root / 'hubert')
config.vocoder.pretrained_model_name_or_path = str(root / 'vocoder')

local_assets = {
    ('Plachta/ASTRAL-quantization', 'bsq32/bsq32_light.pth'): root / 'astral/bsq32/bsq32_light.pth',
    ('Plachta/ASTRAL-quantization', 'bsq2048/bsq2048_light.pth'): root / 'astral/bsq2048/bsq2048_light.pth',
    ('funasr/campplus', 'campplus_cn_common.bin'): root / 'speaker/campplus_cn_common.bin',
}


def local_asset(repo_id, model_filename, config_filename=None):
    if config_filename is not None:
        raise ValueError('Unexpected Seed-VC V2 configuration download')
    return str(local_assets[repo_id, model_filename])


vc_wrapper.load_custom_model_from_hf = local_asset
print('Loading the accent conversion tools', flush=True)
model = instantiate(config)
model.load_checkpoints(
    cfm_checkpoint_path=str(root / 'voice-conversion/v2/cfm_small.pth'),
    ar_checkpoint_path=str(root / 'voice-conversion/v2/ar_base.pth'),
)
model.to(device).eval()
model.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=dtype, device=device)

print('Applying the Polish reference accent to the spoken guide.', flush=True)
result = None
for _, completed in model.convert_voice_with_streaming(
    source_audio_path=source, target_audio_path=reference, diffusion_steps=25,
    length_adjust=1.0, intelligebility_cfg_rate=0.7, similarity_cfg_rate=0.7,
    top_p=0.8, temperature=0.85, repetition_penalty=1.1,
    convert_style=True, anonymization_only=False, device=device, dtype=dtype, stream_output=True,
):
    if completed is not None:
        result = completed
if result is None:
    sys.exit('AKUSTIA_UNUSABLE_VOICE_WAVE')
rate, audio = result
if not np.isfinite(audio).all():
    sys.exit('AKUSTIA_NONFINITE_WAVE')
if not audio.size or float(np.var(audio, dtype=np.float64)) <= 1e-10:
    sys.exit('AKUSTIA_UNUSABLE_VOICE_WAVE')
sf.write(output, audio, rate, subtype='PCM_16')
"""
SEED_AUDIO_VALIDATION = """
import sys

import numpy as np
import soundfile as sf

samples = clipped = 0
total = power = 0.
for block in sf.blocks(sys.argv[1], blocksize=65536, dtype='float32'):
    if not np.isfinite(block).all():
        sys.exit('AKUSTIA_NONFINITE_WAVE')
    samples += block.size
    clipped += np.count_nonzero(np.abs(block) >= .9999)
    total += np.sum(block, dtype='float64')
    power += np.sum(np.square(block, dtype='float64'))
if not samples or power / samples - (total / samples) ** 2 <= 1e-10 or clipped / samples >= .25:
    sys.exit('AKUSTIA_UNUSABLE_VOICE_WAVE')
"""
CPU_ARITHMETIC_CHECK = """
import os
import sys

import torch

torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
samples = torch.ones((5000, 10)).transpose(0, 1)
if torch.isfinite(samples).sum().item() != samples.numel() or samples.sum().item() != samples.numel():
    sys.exit('AKUSTIA_CPU_ARITHMETIC_FAILED')
"""
def _check_cancel(stop: threading.Event) -> None:
    if stop.is_set():
        raise InterruptedError("Akustia job was cancelled.")


def _present(path: Path, size: int) -> bool:
    try:
        actual = path.stat().st_size
        return path.is_file() and (actual == size if size else actual > 0)
    except OSError:
        return False


@lru_cache(maxsize=128)
def _pinned_digest(path: Path, size: int, mtime_ns: int, ctime_ns: int) -> str:
    # The stat values keep the cache key tied to this file revision.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pinned_asset_ready(path: Path, weight: Weight) -> bool:
    try:
        stat = path.stat()
        return stat.st_size == weight.size and _pinned_digest(
            path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        ) == weight.sha256
    except OSError:
        return False


def _roformer_release(device: str) -> Weight | None:
    machine = platform.machine().lower()
    architecture = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
    return ROFORMER_RELEASES.get((platform.system(), architecture, device))


def _roformer_converter_supported() -> bool:
    return platform.system() != "Darwin" or platform.machine().lower() not in ("x86_64", "amd64")


def _extract_roformer(archive: Path, destination: Path, executable: str, stop: threading.Event) -> None:
    with (zipfile.ZipFile(archive) if archive.suffix == ".zip" else tarfile.open(archive, "r:xz")) as bundle:
        if isinstance(bundle, zipfile.ZipFile):
            entries = [(item.filename, item.file_size, not item.is_dir(), item) for item in bundle.infolist()]
            reader = bundle.open
        else:
            entries = [(item.name, item.size, item.isfile(), item) for item in bundle.getmembers()]
            reader = bundle.extractfile
        if len(entries) > 32 or sum(size for _, size, _, _ in entries) > 256 * 1024 * 1024:
            raise RuntimeError("The BS-RoFormer archive contains unexpected files.")
        found = set()
        for name, _, regular, item in entries:
            allowed = name == executable or re.fullmatch(r"(?:lib)?ggml[\w.-]*\.(?:dll|so(?:\.\d+)*|dylib)", name)
            if not regular or not allowed or name.casefold() in found:
                raise RuntimeError("The BS-RoFormer archive contains an unexpected path or file.")
            _check_cancel(stop)
            target = destination / name
            with reader(item) as content, target.open("xb") as output:
                shutil.copyfileobj(content, output)
            if name == executable:
                target.chmod(0o755)
            found.add(name.casefold())
        if executable.casefold() not in found:
            raise RuntimeError("The BS-RoFormer archive is missing its runner.")


def _resample_blocks(source, target_rate: int, stop: threading.Event):
    """Resample stereo in bounded blocks with an aligned filter context."""
    from math import gcd

    import numpy as np
    from scipy.signal import resample_poly

    common = gcd(source.samplerate, target_rate)
    up, down = target_rate // common, source.samplerate // common
    block = source.samplerate * 8
    # The context is an integer number of filter phases at both sample rates.
    context = down * max(1, source.samplerate // (20 * down))
    for start in range(0, source.frames, block):
        _check_cancel(stop)
        end = min(source.frames, start + block)
        head = max(0, start - context)
        tail = min(source.frames, end + context)
        source.seek(head)
        samples = source.read(tail - head, dtype="float32", always_2d=True)
        if len(samples) != tail - head or not np.isfinite(samples).all():
            raise RuntimeError("The vocal processor encountered invalid audio samples.")
        rendered = resample_poly(samples, up, down, axis=0)
        first = (start - head) * up // down
        last = ((end - head) * up + down - 1) // down
        yield rendered[first:last]


@lru_cache(maxsize=1)
def _host_frcrn_python() -> Path | None:
    if sys.version_info[:2] != (3, 11):
        return None
    try:
        if version("torch").split("+", 1)[0] != PYTORCH_DISTRIBUTIONS["cpu"][0]:
            return None
        for package in ("numpy", "scipy", "soundfile"):
            version(package)
    except PackageNotFoundError:
        return None
    executable = Path(sys.executable)
    console = executable.with_name("python.exe")
    if executable.name.lower() == "pythonw.exe" and console.is_file():
        return console
    return executable


def _frcrn_windows(audio, predict, on_window: Callable[[int, int], None]):
    """The audition's eight-second windows and two-second stereo crossfades."""
    import numpy as np

    window = FRCRN_RATE * 8
    overlap = FRCRN_RATE * 2
    border = overlap // 2
    padded = np.pad(audio, ((border, border), (0, 0)), mode="reflect")
    starts = range(0, len(padded), window - overlap)
    fade = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    mixed = np.zeros_like(padded)
    gain = np.zeros(len(padded), dtype=np.float32)
    for index, start in enumerate(starts):
        length = min(window, len(padded) - start)
        chunk = padded[start:start + length]
        if length < window:
            chunk = np.pad(chunk, ((0, window - length), (0, 0)), mode="reflect")
        blend = np.ones(window, dtype=np.float32)
        if index:
            blend[:overlap] = fade
        if index + 1 < len(starts):
            blend[-overlap:] = 1 - fade
        gain[start:start + length] += blend[:length]
        for channel in range(2):
            estimate = np.asarray(predict(np.ascontiguousarray(chunk[:, channel])), dtype=np.float32)
            if (estimate.ndim != 1 or abs(len(estimate) - window) > 320 or not np.isfinite(estimate).all()):
                raise RuntimeError("FRCRN returned audio with invalid samples or timing.")
            if len(estimate) < window:
                estimate = np.pad(estimate, (0, window - len(estimate)))
            mixed[start:start + length, channel] += estimate[:length] * blend[:length]
        on_window(index + 1, len(starts))
    middle = slice(border, border + len(audio))
    if np.any(gain[middle] <= 0):
        raise RuntimeError("FRCRN skipped part of the vocal timeline.")
    return mixed[middle] / gain[middle, None]


def _frcrn_worker(assets: Path, source: Path, target: Path) -> None:
    """Run the pinned FRCRN model in its own process and restore the input timeline."""
    from types import SimpleNamespace

    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(assets))
    from frcrn_se.frcrn import FRCRN_SE_16K

    with sf.SoundFile(source) as vocal:
        if (vocal.samplerate, vocal.channels) != (48000, 2) or vocal.frames <= 0:
            raise RuntimeError("FRCRN needs a 48 kHz stereo vocal stem.")
        frames = vocal.frames
        samples = np.concatenate(list(_resample_blocks(vocal, FRCRN_RATE, threading.Event())))
    # The publisher's FRCRN_SE_16K inference configuration.
    settings = SimpleNamespace(win_len=640, win_inc=320, fft_len=640, win_type="hann")
    model = FRCRN_SE_16K(settings).model
    state = torch.load(assets / FRCRN_MODEL.name, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("model", state)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    del state
    model.eval()

    def predict(channel):
        tensor = torch.from_numpy(channel[None, :])
        return model.inference(tensor).detach().cpu().numpy().reshape(-1)

    with torch.inference_mode():
        cleaned = _frcrn_windows(samples, predict,
                                 lambda number, total: print(f"FRCRN_WINDOW {number} {total}", flush=True))
    del model, samples
    restored = resample_poly(cleaned, 3, 1, axis=0)[:frames]
    if restored.shape != (frames, 2) or not np.isfinite(restored).all():
        raise RuntimeError("FRCRN did not preserve the vocal timeline.")
    peak = float(np.max(np.abs(restored)))
    if peak < 1 / 32768:
        raise RuntimeError("AKUSTIA_UNUSABLE_VOICE_WAVE: FRCRN produced a silent stem.")
    if peak > 32767 / 32768:
        restored *= (32767 / 32768) / peak
        print("FRCRN_HEADROOM", flush=True)
    sf.write(target, restored, 48000, subtype="PCM_16")


def _asset_url(repo: str, revision: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{file}"


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        devices = ctypes.c_int()
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(devices)) == 0 and devices.value > 0
    except (OSError, AttributeError):
        return False


def _download(url: str, path: Path, weight: Weight, report: Report, stop: threading.Event,
              description: str | None = None) -> None:
    _check_cancel(stop)
    if _present(path, weight.size):
        try:
            with path.open("rb") as cached:
                if hashlib.file_digest(cached, "sha256").hexdigest() == weight.sha256:
                    return
        except OSError:
            raise RuntimeError(f"Could not open {weight.name}. Check access to the Akustia model folder.") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    if weight.size and shutil.disk_usage(path.parent).free < weight.size:
        raise RuntimeError(f"There is not enough disk space to download {weight.name}.")
    temporary = path.with_name(path.name + ".part")
    downloaded = 0
    last_percent = -1
    digest = hashlib.sha256()
    try:
        request = Request(url, headers={"User-Agent": "Mymio-Akustia/1"})
        with urlopen(request, timeout=20) as response, temporary.open("wb") as output:
            if urlparse(response.geturl()).scheme != "https":
                raise RuntimeError("The asset publisher redirected the download to an insecure connection.")
            total = weight.size or int(response.headers.get("Content-Length", "0"))
            while True:
                _check_cancel(stop)
                block = response.read(1024 * 1024)
                if not block:
                    break
                downloaded += len(block)
                if total and downloaded > total:
                    raise RuntimeError(f"{weight.name} is larger than expected.")
                digest.update(block)
                output.write(block)
                percent = min(99, downloaded * 100 // total) if total else None
                if percent is not None and percent != last_percent:
                    last_percent = percent
                    report("download", percent, f"Downloading {description or weight.name}")
        if not downloaded or weight.size and downloaded != weight.size:
            raise RuntimeError(f"{weight.name} ended before the expected file size.")
        if digest.hexdigest() != weight.sha256:
            raise RuntimeError(f"{weight.name} did not pass its checksum. Try the download again.")
        _check_cancel(stop)
        temporary.replace(path)
    except InterruptedError:
        raise
    except (HTTPError, URLError, OSError) as exc:
        raise RuntimeError(f"Could not download {weight.name}. Check the internet connection and free disk space.") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"], timeout=4,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


class WorkerFailure(RuntimeError):
    def __init__(self, message, reason, returncode=None, diagnostic_tail=""):
        super().__init__(message)
        self.reason = reason
        self.returncode = returncode
        self.diagnostic_tail = diagnostic_tail


def worker_reason(output):
    diagnostic = output.lower()
    scores = (
        ("invalid_audio", ("akustia_nonfinite_wave", "akustia_unusable_voice_wave",
                           "returned invalid audio", "returned a silent or invalid vocal")),
        ("arithmetic", ("akustia_cpu_arithmetic_failed",)),
        ("memory", ("out of memory", "bad_alloc", "cannot allocate memory", "not enough memory",
                    "paging file is too small", "memoryerror")),
        ("disk_space", ("no space left", "disk full", "not enough space on the disk")),
        ("filter_range", ("digital filter critical frequencies", "filter critical frequencies must")),
        ("audio_timing", ("did not preserve the vocal timing", "did not preserve the original vocal timing",
                          "changed the track length", "unexpected timing or audio format", "did not match the song timing")),
        ("damaged_download", ("did not pass its checksum", "failed verification", "ended before the expected file size")),
        ("permissions", ("permissionerror", "access is denied", "permission denied")),
        ("network", ("could not download", "connection refused", "remote end closed connection")),
        ("decode_audio", ("invalid data found when processing input", "could not be decoded", "moov atom not found")),
        ("dependency", ("modulenotfounderror", "dll load failed", "importerror", "winerror 126")),
        ("device", ("ggml_backend=", "cuda is not available")),
    )
    return next((reason for reason, tokens in scores if any(token in diagnostic for token in tokens)), "worker_exit")


def _worker_clock():
    """Windows' unbiased clock excludes time the computer spent suspended."""
    if os.name == "nt":
        import ctypes

        ticks = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
            return ticks.value / 10_000_000
    return time.monotonic()


def _run(command: list[str], *, cwd: Path, env: dict[str, str], stop: threading.Event,
         label: str, timeout: int = 3600, observe: Callable[[str], bool | None] | None = None,
         progress_timeout: int | None = None) -> None:
    _check_cancel(stop)
    tail: deque[str] = deque(maxlen=30)
    updates: deque[str] = deque(maxlen=100)
    creationflags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", creationflags=creationflags,
                                   start_new_session=os.name != "nt")
    except OSError as exc:
        raise WorkerFailure(f"Could not start {label}. Check its runtime in Akustia setup.",
                            "worker_start", diagnostic_tail=str(exc)) from exc

    def read_output() -> None:
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                tail.append(line[-800:])
                if observe:
                    updates.append(line)

    def report_updates() -> None:
        nonlocal last_progress
        if observe:
            while updates:
                if observe(updates.popleft()):
                    last_progress = _worker_clock()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    last_progress = _worker_clock()
    deadline = last_progress + timeout
    try:
        while process.poll() is None:
            stop.wait(0.2)
            _check_cancel(stop)
            report_updates()
            now = _worker_clock()
            if now > deadline or (progress_timeout is not None and now - last_progress > progress_timeout):
                raise WorkerFailure(f"{label} ran out of time. Try a shorter clip or review the engine setup.",
                                    "timeout", diagnostic_tail="".join(tail.copy()))
        reader.join(timeout=2)
        _check_cancel(stop)
        report_updates()
    finally:
        if process.poll() is None:
            _stop_process(process)
        reader.join(timeout=2)
    if process.returncode:
        output = "".join(tail.copy())
        reason = worker_reason(output)
        diagnostic = output.lower()
        message = None
        if "akustia_nonfinite_wave" in diagnostic:
            message = "The voice model returned invalid audio. Try a different clean recording and render again."
        elif "akustia_unusable_voice_wave" in diagnostic:
            message = "The voice model returned silent or severely distorted audio. Try a different clean recording and render again."
        elif reason == "arithmetic":
            message = "The installed CPU audio libraries produced incorrect results. Repair this model in Akustia setup."
        guidance = {
            "device": "The selected device is unavailable. Choose CPU in Akustia setup or check the GPU runtime.",
            "memory": "The device ran out of memory. Try a shorter clip, free memory or switch to CPU.",
            "disk_space": "Free disk space and retry.",
            "dependency": "Repair the runtime in Akustia setup. A dependency could not be loaded.",
        }
        hint = guidance.get(reason, "Check Akustia setup and try again.")
        raise WorkerFailure(message or f"{label} exited with code {process.returncode}. {hint}",
                            reason, process.returncode, output)


def _checked_wav(path: Path) -> Path:
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
        if path.stat().st_size > 44 and header[:4] in (b"RIFF", b"RF64") and header[8:] == b"WAVE":
            return path
    except OSError:
        pass
    raise RuntimeError("The engine finished without a readable WAV file. Try a shorter clip or repair the engine in setup.")


def _checked_music(path: Path, stop: threading.Event) -> Path:
    try:
        with wave.open(str(_checked_wav(path)), "rb") as recording:
            channels = recording.getnchannels()
            if channels not in (1, 2) or recording.getsampwidth() != 2:
                raise wave.Error("Expected signed 16-bit PCM")
            sums = [0] * channels
            squares = [0] * channels
            frames = 0
            while chunk := recording.readframes(32768):
                _check_cancel(stop)
                samples = array("h", chunk)
                if sys.byteorder != "little":
                    samples.byteswap()
                frames += len(samples) // channels
                for channel in range(channels):
                    values = samples[channel::channels]
                    sums[channel] += sum(values)
                    squares[channel] += sum(value * value for value in values)
            if frames == recording.getnframes() and frames:
                means = [total / frames for total in sums]
                variances = [power / frames - mean * mean for power, mean in zip(squares, means, strict=True)]
                biased = any(abs(mean) > 1024 and mean * mean > variance
                             for mean, variance in zip(means, variances, strict=True))
                if max(variances) >= 64 and not biased:
                    return path
    except (EOFError, OSError, ValueError, wave.Error) as exc:
        raise RuntimeError("ACE-Step returned an unreadable music track. Try rendering again.") from exc
    raise RuntimeError("ACE-Step returned silent or distorted music. Try a longer length or a different seed.")


class Engines:
    def __init__(self, home: Path, ffmpeg: str | None):
        self.home = home.resolve()
        self.ffmpeg = ffmpeg
        self.runtime = self.home / "runtimes"
        self.models = self.home / "models"

    def _base_env(self) -> dict[str, str]:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
               "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1"}
        for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(name, None)
        if self.ffmpeg and Path(self.ffmpeg).is_file():
            env["PATH"] = str(Path(self.ffmpeg).resolve().parent) + os.pathsep + env.get("PATH", "")
        return env

    def _ace_bin(self) -> Path:
        return Path(os.environ.get("AKUSTIA_ACE_BIN", self.runtime / "ace-step")).expanduser().resolve()

    def _ace_models(self) -> Path:
        return Path(os.environ.get("AKUSTIA_ACE_MODELS", self.models / "ace-step")).expanduser().resolve()

    def _ace_tools(self) -> list[Path]:
        suffix = ".exe" if os.name == "nt" else ""
        return [self._ace_bin() / f"ace-{name}{suffix}" for name in ("lm", "synth")]

    def _seed_dir(self) -> Path:
        return Path(os.environ.get("AKUSTIA_SEED_VC_DIR", self.runtime / "seed-vc")).expanduser().resolve()

    def _python(self, engine: str, device: str) -> Path:
        override = os.environ.get(PYTHON_OVERRIDES[engine])
        if override:
            return Path(override).expanduser().resolve()
        if engine == FRCRN_ENGINE and (host := _host_frcrn_python()) is not None:
            return host
        suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        return self.runtime / f"python-{device}" / suffix

    def _settings_path(self, engine: str) -> Path:
        return self.runtime / f"{engine}.json"

    def _settings(self, engine: str) -> dict:
        try:
            value = json.loads(self._settings_path(engine).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _remember(self, engine: str, device: str) -> None:
        path = self._settings_path(engine)
        temporary = path.with_suffix(".tmp")
        settings = {"device": device}
        if engine not in ("ace-step", SEPARATION_ENGINE):
            settings["torch_version"] = PYTORCH_DISTRIBUTIONS[device][0]
        temporary.write_text(json.dumps(settings), encoding="utf-8")
        temporary.replace(path)

    def _python_ready(self, engine: str, device: str) -> bool:
        expected = PYTORCH_DISTRIBUTIONS[device][0]
        return self._python(engine, device).is_file() and self._settings(engine).get("torch_version") == expected

    def _device(self, engine: str, candidate: str | None = None) -> str:
        if engine in (pitch_shift.ENGINE, vocal_split.ENGINE, FRCRN_ENGINE, CLEANUP_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE) or engine in RESTORATION_ENGINES:
            if candidate in (None, "", "auto", "cpu"):
                return "cpu"
            raise RuntimeError(f"{STAGES[engine]} runs on CPU. Choose CPU in Akustia setup.")
        if engine == SEPARATION_ENGINE:
            saved = self._settings(engine).get("device", "auto")
            device = candidate or (saved if saved in ("auto", "cpu", "vulkan") else "auto")
            if device in ("auto", "cpu", "vulkan"):
                return device
            raise RuntimeError("BS-RoFormer supports CPU or Vulkan. Choose Automatic or CPU in Akustia setup.")
        supported = ("cpu", "vulkan", "cuda") if engine == "ace-step" else ("cpu", "cuda")
        saved = self._settings(engine).get("device")
        device = saved if saved in supported else "cpu"
        if candidate not in (None, "", "auto"):
            device = candidate
        if device not in supported:
            raise RuntimeError(f"{STAGES[engine]} does not support the selected device. Choose CPU in Akustia setup.")
        return device

    def _roformer_tool(self, device: str) -> Path:
        suffix = ".exe" if os.name == "nt" else ""
        return self.runtime / SEPARATION_ENGINE / ROFORMER_VERSION / device / f"bs_roformer-cli{suffix}"

    def _roformer_model(self) -> Path:
        return self.models / SEPARATION_ENGINE / ROFORMER_MODEL.name

    def _mel_model(self) -> Path:
        return self.models / CLEANUP_ENGINE / MEL_MODEL.name

    def _frcrn_assets(self) -> Path:
        return self.models / FRCRN_ENGINE

    @staticmethod
    def _restoration_module(engine: str):
        if engine == "apollo":
            from . import restoration_apollo
            return restoration_apollo
        if engine == "storm":
            from . import restoration_storm
            return restoration_storm
        raise ValueError("Choose an available vocal restoration model.")

    def _restoration_options(self, stop: threading.Event, report: Report) -> dict:
        return {"runtime": self.runtime, "models": self.models,
                "python": Path(os.environ.get("AKUSTIA_PYTHON", sys.executable)).resolve(),
                "run": _run, "env": self._base_env(), "report": report, "stop": stop}

    def _frcrn_weights_ready(self) -> bool:
        assets = self._frcrn_assets()
        return (_pinned_asset_ready(assets / FRCRN_MODEL.name, FRCRN_MODEL) and
                all(_pinned_asset_ready(assets / "frcrn_se" / item.name, item) for item in FRCRN_MODULES))

    def _roformer_tool_ready(self, device: str) -> bool:
        tool = self._roformer_tool(device)
        if not tool.is_file():
            return False
        system = platform.system()
        if system == "Windows":
            dependencies = ["ggml.dll", "ggml-base.dll", "ggml-cpu.dll"]
            if device == "vulkan":
                dependencies.append("ggml-vulkan.dll")
        elif system == "Darwin":
            dependencies = [f"libggml{part}.0.15.1.dylib" for part in ("", "-base", "-cpu", "-blas", "-metal")]
        else:
            dependencies = [f"libggml{part}.so.0.15.1" for part in ("", "-base", "-cpu")]
            if device == "vulkan":
                dependencies.append("libggml-vulkan.so.0.15.1")
        return all(tool.with_name(name).is_file() for name in dependencies)

    def _seed_model_files(self) -> list[tuple[str, Path, Weight]]:
        root = self.models / "seed-vc"
        files = [(_asset_url("Plachta/Seed-VC", SEED_REVISION, item.name), root / item.name, item)
                 for item in SEED_WEIGHTS]
        for repo, revision, cache, weights in SEED_DEPENDENCIES:
            snapshot = self._seed_dir() / cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
            files.extend((_asset_url(repo, revision, item.name), snapshot / item.name, item) for item in weights)
        return files

    def _seed_references(self) -> list[tuple[Path, str]]:
        return [(self._seed_dir() / cache / ("models--" + repo.replace("/", "--")) / "refs/main", revision)
                for repo, revision, cache, _ in SEED_DEPENDENCIES]

    def _seed_models_ready(self) -> bool:
        try:
            return (all(_present(path, weight.size) for _, path, weight in self._seed_model_files()) and
                    all(path.read_text(encoding="utf-8") == revision for path, revision in self._seed_references()))
        except (OSError, UnicodeError):
            return False

    def _accent_model_files(self) -> list[tuple[str, Path, Weight]]:
        root = self.models / ACCENT_ENGINE
        return [(_asset_url(repo, revision, asset.name), root / folder / asset.name, asset)
                for repo, revision, folder, weights in SEED_ACCENT_ASSETS for asset in weights]

    def catalog(self) -> list[dict]:
        statuses = []
        managed_ace = os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
        external_ace = "AKUSTIA_ACE_BIN" in os.environ
        for engine, label in STAGES.items():
            device = self._device(engine)
            if engine == pitch_shift.ENGINE:
                runtime_ready = model_ready = pitch_shift.ready(self.runtime, self.models)
                can_setup = pitch_shift.supported()
                devices = ["cpu"] if can_setup else []
                download_gb = 0.0 if model_ready else 0.24
                size_label = "240 MB plus any missing CPU audio libraries"
                missing_runtime = "Install Vocal pitch from Akustia setup."
            elif engine == vocal_split.ENGINE:
                runtime_ready = model_ready = vocal_split.ready(self.runtime, self.models)
                can_setup = vocal_split.supported()
                devices = ["cpu"] if can_setup else []
                download_gb = 0.0 if model_ready else 0.32
                size_label = "320 MB plus the first-time CPU audio libraries"
                missing_runtime = ("Install singer analysis from Akustia setup." if can_setup else
                                   "Singer analysis is unavailable on this platform.")
            elif engine == "ace-step":
                runtime_ready = all(tool.is_file() for tool in self._ace_tools())
                model_ready = all(_present(self._ace_models() / item.name, item.size) for item in ACE_WEIGHTS)
                devices = ["cpu", "vulkan"] if external_ace else ["cpu"]
                if external_ace and _cuda_available():
                    devices.append("cuda")
                download_gb = 3.28
                size_label = "3.3 GB for compact music weights"
                can_setup = runtime_ready or managed_ace and not external_ace
                missing_runtime = ("Install the local ACE-Step runner and compact models." if managed_ace and not external_ace
                                   else "Set AKUSTIA_ACE_BIN to a source-built ACE-Step runtime folder, then open setup again.")
            elif engine == SEPARATION_ENGINE:
                runtime_ready = self._roformer_tool_ready("cpu" if device == "auto" else device)
                model_ready = _pinned_asset_ready(self._roformer_model(), ROFORMER_MODEL)
                supported = _roformer_release("cpu") is not None
                can_setup = supported and (model_ready or _roformer_converter_supported())
                devices = ["auto", "cpu"] if supported else []
                if supported and _roformer_release("vulkan"):
                    devices.append("vulkan")
                download_gb = 0.0 if model_ready else 0.64
                size_label = ("Installed model, up to 23 MB for the runner" if model_ready
                              else "640 MB for the model source plus a first-time conversion runtime")
                missing_runtime = "Install BS-RoFormer and the ViperX vocal separation model."
                if not supported:
                    missing_runtime = "The vocal separation tools are unavailable on this platform."
                elif not can_setup:
                    missing_runtime = "For Intel Macs, copy the verified ViperX GGUF from a setup on another computer."
            elif engine == FRCRN_ENGINE:
                runtime_ready = self._python_ready(engine, "cpu")
                model_ready = self._frcrn_weights_ready()
                can_setup = (_roformer_converter_supported() or _host_frcrn_python() is not None or
                             bool(os.environ.get(PYTHON_OVERRIDES[engine])))
                devices = ["cpu"] if can_setup else []
                download_gb = 0.0 if model_ready else 0.16
                size_label = "161 MB for the vocal cleaner, plus CPU audio libraries if needed"
                missing_runtime = ("Install FRCRN to clean vocals before replacement." if can_setup else
                                   "Use a compatible local PyTorch interpreter for FRCRN setup on Intel Macs.")
            elif engine == DEREVERB_ENGINE:
                runtime_ready = self._roformer_tool_ready("cpu")
                model_ready = _pinned_asset_ready(self._mel_model(), MEL_MODEL)
                can_setup = _roformer_release("cpu") is not None and (model_ready or _roformer_converter_supported())
                devices = ["cpu"] if can_setup or runtime_ready else []
                download_gb = 0.0 if model_ready else .913
                size_label = "913 MB for the stereo de-reverb checkpoint"
                missing_runtime = ("Install stereo de-reverb from Akustia setup." if can_setup else
                                   "Stereo de-reverb cannot be installed on this system.")
            elif engine in (CLEANUP_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION):
                from . import mossformer
                cleanup = engine == CLEANUP_ENGINE
                runtime_ready = mossformer.runtime_ready(self.runtime) and (not cleanup or self._roformer_tool_ready("cpu"))
                mel_ready = not cleanup or _pinned_asset_ready(self._mel_model(), MEL_MODEL)
                model_ready = mel_ready and mossformer.model_ready(
                    self.runtime, self.models, "sr" if engine == DEFAULT_RESTORATION else "se")
                can_setup = mossformer.supported() and (not cleanup or (
                    _roformer_release("cpu") is not None and (mel_ready or _roformer_converter_supported())))
                devices = ["cpu"] if can_setup or runtime_ready else []
                download_gb = 0.0 if model_ready else (
                    .44 if engine == DEFAULT_RESTORATION else 1.14 if not mel_ready else .22)
                size_label = f"{round(download_gb * 1000)} MB for model files, plus CPU audio libraries if needed"
                missing_runtime = (f"Install {label} from Akustia setup." if can_setup else
                                   f"The local {label} setup is unavailable on this system.")
            elif engine in RESTORATION_ENGINES:
                module = self._restoration_module(engine)
                runtime_ready = model_ready = module.ready(self.runtime, self.models)
                can_setup = module.supported()
                devices = ["cpu"] if can_setup or runtime_ready else []
                download_gb = 0.0 if model_ready else (.067 if engine == "apollo" else 1.085)
                size_label = ("67 MB for the model, plus CPU audio libraries if needed" if engine == "apollo" else
                              "1.1 GB for the model, plus CPU audio libraries if needed")
                missing_runtime = (f"Install {label} to restore vocals before conversion." if can_setup else
                                   f"The local {label} setup is unavailable on this system.")
            elif engine == ACCENT_ENGINE:
                files = self._accent_model_files()
                runtime_ready = self._python_ready(engine, device) and (self._seed_dir() / "inference_v2.py").is_file()
                model_ready = all(_present(path, weight.size) for _, path, weight in files)
                devices = ["cpu", "cuda"] if _cuda_available() else ["cpu"]
                download_gb = round(sum(weight.size for _, _, weight in files) / 1_000_000_000, 2)
                size_label = "2.6 GB plus the first-time PyTorch runtime"
                can_setup = True
                missing_runtime = "Install Seed-VC V2 to try Polish accent conversion on short spoken clips."
            else:
                runtime_ready = self._python_ready(engine, device) and (self._seed_dir() / "inference.py").is_file()
                model_ready = self._seed_models_ready()
                devices = ["cpu", "cuda"] if _cuda_available() else ["cpu"]
                download_gb = 2.49
                size_label = "2.5 GB plus the first-time PyTorch runtime"
                can_setup = True
                missing_runtime = "Install Seed-VC and its singing conversion models."
            ready = runtime_ready and model_ready and device in devices
            message = f"Ready on {device.upper()}." if ready else missing_runtime
            if runtime_ready and not model_ready and can_setup:
                message = "Model files are missing. Open setup to download them."
            if device not in devices and can_setup:
                message = f"The selected {device.upper()} device is unavailable. Open setup and choose CPU."
            statuses.append({"id": engine, "label": label, "ready": ready, "message": message,
                             "runtime_ready": runtime_ready, "model_ready": model_ready, "device": device,
                             "devices": devices, "can_setup": can_setup, "download_gb": download_gb,
                             "download_size_label": size_label})
        return statuses

    def _install_ace(self, device: str, report: Report, stop: threading.Event) -> None:
        tools = self._ace_tools()
        if not all(tool.is_file() for tool in tools):
            if "AKUSTIA_ACE_BIN" in os.environ:
                raise RuntimeError("The configured ACE-Step folder must contain both ace-lm and ace-synth.")
            if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
                raise RuntimeError("Build ACE-Step for this system and set AKUSTIA_ACE_BIN to its output folder.")
            if device != "cpu":
                raise RuntimeError("The managed ACE-Step runner uses CPU. Set AKUSTIA_ACE_BIN to your GPU build to use GPU.")
            self._install_ace_release(report, stop)
        if device != "cpu" and "AKUSTIA_ACE_BIN" not in os.environ:
            raise RuntimeError("This ACE-Step runner uses CPU. To use GPU, set AKUSTIA_ACE_BIN to your GPU build.")
        for tool in tools:
            _run([str(tool), "--help"], cwd=tool.parent, env=self._base_env(), stop=stop,
                 timeout=30, label="ACE-Step runtime check")
        labels = ("the music text encoder", "the lyrics writer", "the music generation model", "the music audio decoder")
        for item, description in zip(ACE_WEIGHTS, labels, strict=True):
            url = _asset_url("Serveurperso/ACE-Step-1.5-GGUF", ACE_REVISION, item.name)
            _download(url, self._ace_models() / item.name, item, report, stop, description)

    def _install_ace_release(self, report: Report, stop: threading.Event) -> None:
        report("setup", None, "Finding the official Akustia CPU runner")
        try:
            request = Request(f"{ACE_RELEASE_ROOT}/latest/download/akustia-release.json",
                              headers={"User-Agent": "Mymio-Akustia/1"})
            with urlopen(request, timeout=20) as response:
                raw = response.read(128 * 1024 + 1)
            if len(raw) > 128 * 1024:
                raise ValueError("Invalid release manifest size")
            metadata = json.loads(raw)
            asset = next(item for item in metadata["assets"] if item["name"] == ACE_ARCHIVE)
            tag = metadata["tag_name"]
            digest = asset["digest"].removeprefix("sha256:").lower()
            size = asset["size"]
            if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", tag) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid release tag or checksum")
            if type(size) is not int or not 0 < size <= 200 * 1024 * 1024:
                raise ValueError("Invalid archive size")
            url = f"{ACE_RELEASE_ROOT}/download/{tag}/{ACE_ARCHIVE}"
            if asset["browser_download_url"] != url:
                raise ValueError("Unexpected release source")
        except (URLError, OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
            raise RuntimeError("The official Akustia CPU runner could not be found. Try setup again or configure a source-built runner.") from exc
        _check_cancel(stop)
        with tempfile.TemporaryDirectory(prefix="ace-install-", dir=self.runtime) as scratch:
            directory = Path(scratch)
            archive = directory / ACE_ARCHIVE
            _download(url, archive, Weight(ACE_ARCHIVE, size, digest), report, stop, "the ACE-Step CPU runner")
            binaries = directory / "bin"
            binaries.mkdir()
            expected = {"ace-lm.exe", "ace-synth.exe"}
            found: set[str] = set()
            with zipfile.ZipFile(archive) as bundle:
                entries = bundle.infolist()
                if not 2 <= len(entries) <= 80 or sum(entry.file_size for entry in entries) > 200 * 1024 * 1024:
                    raise RuntimeError("The ACE-Step runner archive contains unexpected files.")
                for entry in entries:
                    name = entry.filename.lower()
                    allowed = name in expected or bool(re.fullmatch(r"[a-z0-9_.-]+\.(dll|txt|md)", name))
                    allowed = allowed or name in {"license", "copying"}
                    if not allowed or entry.is_dir() or name in found or ntpath.basename(name) != name:
                        raise RuntimeError("The ACE-Step runner archive contains an unexpected path or file.")
                    _check_cancel(stop)
                    with bundle.open(entry) as source, (binaries / entry.filename).open("wb") as output:
                        shutil.copyfileobj(source, output)
                    found.add(name)
            if not expected.issubset(found):
                raise RuntimeError("The official runner is missing an ACE-Step program.")
            target = self._ace_bin()
            target.mkdir(parents=True, exist_ok=True)
            for file in sorted(binaries.iterdir(), key=lambda value: value.suffix == ".exe"):
                file.replace(target / file.name)

    def _python_env(self, engine: str, device: str) -> dict[str, str]:
        env = self._base_env()
        env["TORCH_HOME"] = str(self.models / "torch")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        if engine == "seed-vc":
            env["HF_HUB_CACHE"] = str(self._seed_dir() / "checkpoints/hf_cache")
        if engine in (ACCENT_ENGINE, FRCRN_ENGINE):
            env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        env["OMP_NUM_THREADS"] = str(max(1, min(6, (os.cpu_count() or 2) // 2)))
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        return env

    def _prepare_python(self, engine: str, device: str, report: Report, stop: threading.Event) -> Path:
        python = self._python(engine, device)
        env = self._base_env()
        override = os.environ.get(PYTHON_OVERRIDES[engine])
        if override and not python.is_file():
            raise RuntimeError(f"The configured {engine} Python interpreter could not be found.")
        if not override and not (engine == FRCRN_ENGINE and python == _host_frcrn_python()):
            if not python.is_file():
                base = os.environ.get("AKUSTIA_PYTHON", sys.executable)
                _run([base, "-c", "import sys; assert sys.version_info[:2] == (3, 11)"], cwd=self.home,
                     env=env, stop=stop, label="Akustia Python 3.11 check", timeout=30)
                report("setup", None, "Creating a private Python runtime for Akustia")
                _run([base, "-m", "venv", str(python.parent.parent)], cwd=self.home, env=env, stop=stop,
                     label="Private Python environment setup", timeout=300)
            torch_version, vision_version, index = PYTORCH_DISTRIBUTIONS[device]
            report("setup", None, f"Installing the {device.upper()} audio libraries. This can take several minutes.")
            torch_packages = [f"torch=={torch_version}"]
            if engine != FRCRN_ENGINE:
                torch_packages += [f"torchaudio=={torch_version}", f"torchvision=={vision_version}"]
            if engine != FRCRN_ENGINE or platform.system() != "Darwin":
                torch_packages += ["--index-url", f"https://download.pytorch.org/whl/{index}"]
            _run([str(python), "-m", "pip", "install", *torch_packages],
                 cwd=self.home, env=env, stop=stop,
                 label="PyTorch setup")
            packages = (("numpy==1.26.4", "scipy==1.13.1", "soundfile==0.12.1")
                        if engine == FRCRN_ENGINE else SEED_PACKAGES)
            if engine == ACCENT_ENGINE:
                packages += SEED_ACCENT_PACKAGES
            report("setup", None, f"Installing the {STAGES[engine].lower()} libraries")
            _run([str(python), "-m", "pip", "install", *packages], cwd=self.home, env=env, stop=stop,
                 label=f"{STAGES[engine]} library setup")
        imports = ("import torch, numpy, scipy, soundfile" if engine == FRCRN_ENGINE else
                   "import torch, torchaudio, transformers, librosa, scipy, yaml, dac, munch, soundfile")
        if engine == ACCENT_ENGINE:
            imports += "; import hydra, pydub"
        if device == "cuda":
            imports += "; assert torch.cuda.is_available(), 'CUDA is not available'"
        runtime_env = self._python_env(engine, device)
        _run([str(python), "-c", imports], cwd=self.home, env=runtime_env, stop=stop,
             label=f"{STAGES[engine]} runtime check", timeout=180)
        if device == "cpu":
            _run([str(python), "-c", CPU_ARITHMETIC_CHECK], cwd=self.home, env=runtime_env, stop=stop,
                 label="CPU audio runtime check", timeout=30)
        return python

    def _prepare_seed_source(self, report: Report, stop: threading.Event) -> None:
        source = self._seed_dir()
        if (source / "inference.py").is_file():
            return
        if "AKUSTIA_SEED_VC_DIR" in os.environ:
            raise RuntimeError("The configured Seed-VC source folder does not contain inference.py.")
        report("setup", None, "Preparing the pinned Seed-VC source")
        with tempfile.TemporaryDirectory(prefix="seed-source-", dir=self.runtime) as scratch:
            directory = Path(scratch)
            archive = directory / "seed-vc.zip"
            _download(SEED_SOURCE, archive, Weight(archive.name, SEED_ARCHIVE_SIZE, SEED_ARCHIVE_SHA), report, stop,
                      "the Seed-VC source code")
            temporary = directory / "seed-vc"
            temporary.mkdir()
            with zipfile.ZipFile(archive) as package:
                entries = package.infolist()
                if len(entries) > 3000 or sum(entry.file_size for entry in entries) > 200 * 1024 * 1024:
                    raise RuntimeError("The Seed-VC source archive contains unexpected files.")
                for entry in entries:
                    _check_cancel(stop)
                    parts = PurePosixPath(entry.filename).parts
                    safe = parts and parts[0] == f"seed-vc-{SEED_COMMIT}"
                    safe = safe and all(part != ".." and ":" not in part and "\\" not in part for part in parts)
                    if not safe:
                        raise RuntimeError("The Seed-VC source archive contains an unexpected path.")
                    if entry.is_dir():
                        continue
                    target = temporary.joinpath(*parts[1:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(entry) as content, target.open("xb") as output:
                        shutil.copyfileobj(content, output)
            if not (temporary / "inference.py").is_file():
                raise RuntimeError("The Seed-VC source is incomplete. Retry setup.")
            temporary.replace(source)

    def _install_roformer_tool(self, device: str, report: Report, stop: threading.Event) -> None:
        tool = self._roformer_tool(device)
        release = _roformer_release(device)
        if release is None:
            raise RuntimeError(f"There is no BS-RoFormer {device.upper()} runner for this platform.")
        if self._roformer_tool_ready(device):
            return
        with tempfile.TemporaryDirectory(prefix="roformer-runner-", dir=self.runtime) as temporary:
            scratch = Path(temporary)
            archive = scratch / release.name
            url = f"https://github.com/{ROFORMER_REPO}/releases/download/{ROFORMER_VERSION}/{release.name}"
            _download(url, archive, release, report, stop, f"the BS-RoFormer {device.upper()} runner")
            binaries = scratch / "bin"
            binaries.mkdir()
            _extract_roformer(archive, binaries, tool.name, stop)
            _check_cancel(stop)
            tool.parent.mkdir(parents=True, exist_ok=True)
            for path in sorted(binaries.iterdir(), key=lambda file: file.name == tool.name):
                path.replace(tool.parent / path.name)

    def _prepare_roformer_model(self, report: Report, stop: threading.Event, *, mel=False) -> None:
        model = self._mel_model() if mel else self._roformer_model()
        expected = MEL_MODEL if mel else ROFORMER_MODEL
        checkpoint = MEL_CHECKPOINT if mel else ROFORMER_CHECKPOINT
        config = MEL_CONFIG if mel else ROFORMER_CONFIG
        if _pinned_asset_ready(model, expected):
            return
        model.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(model.parent).free < 3 * 1024**3:
            raise RuntimeError("Free at least 3 GB of disk space to prepare BS-RoFormer.")
        with tempfile.TemporaryDirectory(prefix="roformer-model-", dir=model.parent) as temporary:
            scratch = Path(temporary)
            checkpoint_url = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
            converter_url = f"https://raw.githubusercontent.com/{ROFORMER_REPO}/{ROFORMER_REVISION}/scripts/"
            config_url = ("https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/"
                          f"{ROFORMER_CONFIG_REVISION}/configs/viperx/")
            urls = [(converter_url + ROFORMER_CONVERTER.name, ROFORMER_CONVERTER)]
            for base_url, weight in ((checkpoint_url, checkpoint), (config_url, config)):
                url = _asset_url(MEL_REPOSITORY, MEL_REVISION, weight.name) if mel else base_url + weight.name
                urls.append((url, weight))
            for url, weight in urls:
                _download(url, scratch / weight.name, weight, report, stop, weight.name)
            env = self._base_env()
            env.update(CUDA_VISIBLE_DEVICES="-1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", OMP_NUM_THREADS="2")
            python = scratch / ("converter/Scripts/python.exe" if os.name == "nt" else "converter/bin/python")
            base = os.environ.get("AKUSTIA_PYTHON", sys.executable)
            report("setup", None, "Installing private BS-RoFormer conversion tools.")
            _run([base, "-m", "venv", str(scratch / "converter")], cwd=scratch, env=env, stop=stop,
                 label="BS-RoFormer Python environment", timeout=300)
            torch = ["torch==2.8.0"]
            if platform.system() != "Darwin":
                torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
            _run([str(python), "-m", "pip", "install", *torch], cwd=scratch, env=env, stop=stop,
                 label="BS-RoFormer CPU conversion libraries")
            _run([str(python), "-m", "pip", "install", "numpy==1.26.4", "scipy==1.13.1",
                  "gguf==0.19.0", "librosa==0.10.2", "einops==0.8.2", "PyYAML==6.0.2"],
                 cwd=scratch, env=env, stop=stop, label="BS-RoFormer GGUF conversion libraries")
            model_label = "anvuew stereo de-reverb" if mel else "ViperX vocal separation"
            report("setup", None, f"Preparing {model_label} locally.")
            converted = scratch / expected.name
            _run([str(python), str(scratch / ROFORMER_CONVERTER.name), "--ckpt", str(scratch / checkpoint.name),
                  "--config", str(scratch / config.name), "--out", str(converted), "--dtype", "fp16",
                  "--arch", "mel_band" if mel else "bs"],
                 cwd=scratch, env=env, stop=stop, label=f"{model_label} FP16 conversion")
            if not _pinned_asset_ready(converted, expected):
                raise RuntimeError(f"The converted {model_label} model did not match the verified checkpoint.")
            _check_cancel(stop)
            converted.replace(model)

    def _install_roformer(self, device: str, report: Report, stop: threading.Event) -> None:
        if not _roformer_converter_supported() and not _pinned_asset_ready(self._roformer_model(), ROFORMER_MODEL):
            raise RuntimeError("For Intel Macs, copy the verified ViperX GGUF from a setup on another computer.")
        self._install_roformer_tool("cpu" if device == "auto" else device, report, stop)
        if device == "auto" and _roformer_release("vulkan"):
            try:
                self._install_roformer_tool("vulkan", report, stop)
            except RuntimeError:
                report("setup", None, "The Vulkan runner could not be installed. BS-RoFormer will use CPU.")
        self._prepare_roformer_model(report, stop)

    def _install_frcrn(self, report: Report, stop: threading.Event) -> None:
        self._prepare_python(FRCRN_ENGINE, "cpu", report, stop)
        assets = self._frcrn_assets()
        for item in FRCRN_MODULES:
            _download(FRCRN_SOURCE + item.name, assets / "frcrn_se" / item.name, item, report, stop,
                      "the verified ClearVoice FRCRN source")
        model_url = _asset_url(FRCRN_REPOSITORY, FRCRN_REVISION, FRCRN_MODEL.name)
        _download(model_url, assets / FRCRN_MODEL.name, FRCRN_MODEL, report, stop,
                  "the 16 kHz FRCRN vocal cleanup model")

    def setup(self, engine: str, device: str, report: Report, stop: threading.Event) -> None:
        engine = {"ace": "ace-step", "ace_step": "ace-step", "seed_vc": "seed-vc"}.get(engine, engine)
        if engine not in STAGES:
            raise RuntimeError("Select an Akustia engine to install.")
        device = self._device(engine, device)
        if device == "cuda" and not _cuda_available():
            raise RuntimeError("Akustia could not find an NVIDIA CUDA device. Choose CPU, or use Vulkan with a compatible ACE-Step build.")
        self.runtime.mkdir(parents=True, exist_ok=True)
        _check_cancel(stop)
        if engine == "ace-step":
            self._install_ace(device, report, stop)
        elif engine == SEPARATION_ENGINE:
            self._install_roformer(device, report, stop)
        elif engine == vocal_split.ENGINE:
            vocal_split.install(self.runtime, self.models, report, stop, self._base_env())
        elif engine == pitch_shift.ENGINE:
            pitch_shift.install(self.runtime, self.models, report, stop, self._base_env())
        elif engine == FRCRN_ENGINE:
            self._install_frcrn(report, stop)
        elif engine in (CLEANUP_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION):
            from . import mossformer
            if engine in (CLEANUP_ENGINE, DEREVERB_ENGINE):
                self._install_roformer_tool("cpu", report, stop)
                if _roformer_release("vulkan"):
                    try:
                        self._install_roformer_tool("vulkan", report, stop)
                    except RuntimeError:
                        report("setup", None, "Vulkan is unavailable. Vocal cleanup will use CPU.")
                self._prepare_roformer_model(report, stop, mel=True)
            if engine != DEREVERB_ENGINE:
                mossformer.install(self.runtime, self.models, "sr" if engine == DEFAULT_RESTORATION else "se",
                                   report, stop, self._base_env())
        elif engine in RESTORATION_ENGINES:
            module = self._restoration_module(engine)
            module.install(**self._restoration_options(stop, report))
        else:
            self._prepare_seed_source(report, stop)
            if engine == ACCENT_ENGINE and not (self._seed_dir() / "inference_v2.py").is_file():
                raise RuntimeError("The configured Seed-VC folder lacks V2. Restore the pinned source and retry setup.")
            self._prepare_python(engine, device, report, stop)
            if engine == ACCENT_ENGINE:
                assets = self._accent_model_files()
                for index, (url, path, weight) in enumerate(assets, start=1):
                    _download(url, path, weight, report, stop,
                              f"Polish accent model files ({index} of {len(assets)})")
            else:
                labels = {SEED_CHECKPOINT: "the singing conversion model", SEED_CONFIG: "the singing model configuration",
                          "rmvpe.pt": "the pitch tracker", "campplus_cn_common.bin": "the voice reference encoder",
                          "model.safetensors": "the singing analysis model", "bigvgan_generator.pt": "the singing audio decoder"}
                for url, path, weight in self._seed_model_files():
                    _download(url, path, weight, report, stop, labels.get(weight.name, "voice model settings"))
                for main, revision in self._seed_references():
                    main.parent.mkdir(parents=True, exist_ok=True)
                    main.write_text(revision, encoding="utf-8")
        _check_cancel(stop)
        self._remember(engine, device)
        report("setup", 100, f"{STAGES[engine]} is ready on {device.upper()}.")

    def shift_pitch(self, source, reference, target, settings, report, stop):
        return pitch_shift.run(self.runtime, self.models, source, reference, target, settings, report, stop,
                               self._base_env())

    def analyze_singers(self, source, target, options, report, stop):
        return vocal_split.analyze(self.runtime, self.models, source, target, options, report, stop, self._base_env())

    def _require(self, engine: str, device: str) -> None:
        status = next(item for item in self.catalog() if item["id"] == engine)
        if not status["ready"]:
            raise RuntimeError(f"{STAGES[engine]} is not set up. {status['message']}")
        if engine == "ace-step" and device not in status["devices"]:
            raise RuntimeError("The installed ACE-Step runtime uses CPU. Choose CPU or configure an external GPU build.")
        if engine != "ace-step" and device != status["device"]:
            raise RuntimeError(f"Set up {STAGES[engine]} on {device.upper()} before using it on this device.")

    def music(self, spec: dict, target: Path, report: Report, stop: threading.Event) -> None:
        device = self._device("ace-step", spec.get("device"))
        self._require("ace-step", device)
        caption = str(spec.get("prompt") or spec.get("caption") or "").strip() or "A melodic song shaped around these lyrics"
        instrumental = spec.get("instrumental", False)
        isolated_vocal = spec.get("kind") == "vocals"
        if isolated_vocal:
            caption = "Solo lead singing from the first beat, with clear vocals and sparse accompaniment. " + caption
        lyrics = "[Instrumental]" if instrumental else str(spec.get("lyrics") or "").strip()
        language = spec.get("language") or spec.get("vocal_language") or "auto"
        vocal_language = "unknown" if instrumental else "" if language == "auto" else language
        seed = spec.get("seed")
        context = ACE_VOCAL_CONTEXT_SECONDS if isolated_vocal else ACE_CONTEXT_SECONDS
        duration = max(context, spec.get("duration", 30))
        request = {"caption": caption, "lyrics": lyrics, "duration": duration,
                   "vocal_language": vocal_language,
                   "seed": seed if type(seed) is int else -1, "lm_seed": seed if type(seed) is int else -1,
                   "output_format": "wav16", "inference_steps": 8, "lm_batch_size": 1, "synth_batch_size": 1,
                   "lm_mode": "generate", "use_cot_caption": False}
        lm, synth = self._ace_tools()
        env = self._base_env()
        env["GGML_BACKEND"] = {"cpu": "CPU", "vulkan": "Vulkan0", "cuda": "CUDA0"}[device]
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ace-job-", dir=target.parent) as scratch:
            directory = Path(scratch)
            original = directory / "request.json"
            planner_request = request
            if not lyrics and vocal_language in VOCAL_LANGUAGES:
                # With no lyrics, the native planner reads the caption to write the song.
                planner_request = {**request, "caption": caption +
                                   f"\nWrite all sung lyrics in {VOCAL_LANGUAGES[vocal_language]}."}
            original.write_text(json.dumps(planner_request, ensure_ascii=False), encoding="utf-8")
            active = original
            if not instrumental:
                report("arrangement", None, "Arranging the sung performance" if lyrics else "Writing lyrics and planning the song")
                _run([str(lm), "--models", str(self._ace_models()), "--request", str(original)], cwd=lm.parent,
                     env=env, stop=stop, label="ACE-Step song planning")
                active = directory / "request0.json"
                try:
                    plan = json.loads(active.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError("ACE-Step could not plan the song. Add lyrics or choose instrumental and retry.") from exc
                planned_lyrics = lyrics or (plan.get("lyrics") if isinstance(plan, dict) else None)
                if not isinstance(planned_lyrics, str) or not planned_lyrics.strip():
                    raise RuntimeError("ACE-Step could not write lyrics. Add your own lyrics or choose instrumental and retry.")
                codes = plan.get("audio_codes") if isinstance(plan, dict) else None
                if not isinstance(codes, str) or not codes.strip():
                    raise RuntimeError("ACE-Step could not arrange a vocal performance. Try a different prompt or seed.")
                directions = {key: plan[key] for key in ("bpm", "keyscale", "timesignature", "vocal_language") if plan.get(key)}
                if request["vocal_language"]:
                    directions["vocal_language"] = request["vocal_language"]
                active.write_text(json.dumps({**request, **directions, "lyrics": planned_lyrics,
                                              "audio_codes": codes}, ensure_ascii=False), encoding="utf-8")
            report("synthesis", None, "Generating the stereo track")

            def observe(line: str) -> None:
                if line.startswith("[Encode-Text] Per-batch encoding done"):
                    report("synthesis", 15, "Prepared the musical directions")
                elif line.startswith("[Init-Noise] Starting"):
                    report("synthesis", None, "Synthesizing the performance")
                elif line.startswith("[DiT-Generate] Total"):
                    report("synthesis", 80, "Decoding the generated music into audio")
                elif line.startswith("[VAE-Decode") and "] Decode:" in line:
                    report("synthesis", 97, "Writing the stereo track")

            _run([str(synth), "--models", str(self._ace_models()), "--request", str(active)], cwd=synth.parent,
                 env=env, stop=stop, label="ACE-Step music generation", observe=observe)
            _check_cancel(stop)
            _checked_music(active.with_name(active.stem + "0.wav"), stop).replace(target)

    def separate(self, source: Path, directory: Path, report: Report, stop: threading.Event) -> tuple[Path, Path]:
        import soundfile as sf

        device = self._device(SEPARATION_ENGINE)
        self._require(SEPARATION_ENGINE, device)
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="roformer-", dir=directory) as temporary:
            work = Path(temporary)
            input_path = work / "model-input.wav"
            native_path = work / "model-vocals.wav"
            backing = work / "backing.wav"
            with sf.SoundFile(source) as mix:
                if (mix.samplerate, mix.channels) != (48000, 2) or mix.frames <= 0:
                    raise RuntimeError("BS-RoFormer needs a valid 48 kHz stereo mix.")
                source_frames = mix.frames
                report("separation", 0, "Preparing the mix for vocal separation.")
                with sf.SoundFile(input_path, "w", 44100, 2, subtype="FLOAT") as model_input:
                    for block in _resample_blocks(mix, 44100, stop):
                        model_input.write(block)
                    native_frames = model_input.frames

            preferred = "vulkan" if self._roformer_tool_ready("vulkan") else "cpu"
            if device == "auto" and preferred == "vulkan":
                try:
                    self._run_roformer("vulkan", input_path, native_path, report, stop)
                except RuntimeError:
                    _check_cancel(stop)
                    native_path.unlink(missing_ok=True)
                    report("separation", None, "Vulkan is unavailable. Retrying BS-RoFormer on CPU.")
                    self._run_roformer("cpu", input_path, native_path, report, stop)
            else:
                self._run_roformer(preferred if device == "auto" else device, input_path, native_path, report, stop)

            with sf.SoundFile(_checked_wav(native_path)) as vocal, sf.SoundFile(source) as mix:
                if (vocal.samplerate, vocal.channels, vocal.frames) != (44100, 2, native_frames):
                    raise RuntimeError("BS-RoFormer returned a stem with unexpected timing or audio format.")
                with sf.SoundFile(backing, "w", 48000, 2, subtype="FLOAT") as track:
                    for block in _resample_blocks(vocal, 48000, stop):
                        original = mix.read(len(block), dtype="float32", always_2d=True)
                        track.write(original - block[:len(original)])
                    if track.frames != source_frames:
                        raise RuntimeError("The backing track did not match the source length.")

            _check_cancel(stop)
            vocal_out, backing_out = directory / "vocals.wav", directory / "no_vocals.wav"
            native_path.replace(vocal_out)
            backing.replace(backing_out)
        report("separation", 100, "The vocal and backing stems are ready.")
        return vocal_out, backing_out

    def _run_roformer(self, device: str, source: Path, target: Path, report: Report, stop: threading.Event,
                      *, mel=False) -> None:
        tool = self._roformer_tool(device)
        env = self._base_env()
        env.pop("BSR_FORCE_CPU", None)
        if device == "cpu":
            env["BSR_FORCE_CPU"] = "1"
        else:
            env["GGML_VK_DISABLE_COOPMAT2"] = "1"
        env["OMP_NUM_THREADS"] = str(max(1, min(6, (os.cpu_count() or 2) // 2)))
        if os.name != "nt":
            library_path = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
            env[library_path] = str(tool.parent) + os.pathsep + env.get(library_path, "")

        def observe(line: str) -> None:
            if device == "vulkan" and line.startswith("Using backend: ") and "vulkan" not in line.casefold():
                raise RuntimeError("BS-RoFormer could not select a Vulkan device.")
            matched = re.search(r"\]\s*(\d{1,3})\s*%", line)
            if matched:
                if mel:
                    report("cleanup", min(99, int(matched[1])), "Removing stereo reverb.")
                else:
                    report("separation", min(99, int(matched[1])), "Separating vocals from the backing.")

        # ASCII filenames avoid passing the user's profile name through the native CLI's argv.
        weights = self._mel_model() if mel else self._roformer_model()
        try:
            model = os.path.relpath(weights, source.parent)
        except ValueError:
            model = str(weights)
        _run([str(tool), model, source.name, target.name, "--chunk-size", "352800", "--overlap", "2"],
             cwd=source.parent, env=env, stop=stop, label=f"BS-RoFormer {device.upper()} vocal separation", observe=observe)

    def dereverb_vocal(self, source: Path, target: Path, report: Report, stop: threading.Event) -> None:
        import numpy as np
        import soundfile as sf

        self._require(DEREVERB_ENGINE, "cpu")
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mossformer-cleanup-", dir=target.parent) as directory:
            work = Path(directory)
            native, dry, guide = (work / name for name in ("input.wav", "dry.wav", "guide.wav"))
            with sf.SoundFile(source) as vocal:
                if (vocal.samplerate, vocal.channels) != (48000, 2):
                    raise RuntimeError("Vocal cleanup needs a 48 kHz stereo track.")
                frames = vocal.frames
                with sf.SoundFile(native, "w", 44100, 2, subtype="FLOAT") as writer:
                    for block in _resample_blocks(vocal, 44100, stop):
                        writer.write(block)
                    native_frames = writer.frames
            report("cleanup", 0, "Removing stereo reverb.")
            device = "vulkan" if self._roformer_tool_ready("vulkan") else "cpu"
            try:
                self._run_roformer(device, native, dry, report, stop, mel=True)
            except (RuntimeError, ValueError):
                if device != "vulkan":
                    raise
                _check_cancel(stop)
                dry.unlink(missing_ok=True)
                report("cleanup", None, "Retrying stereo de-reverb on CPU.")
                self._run_roformer("cpu", native, dry, report, stop, mel=True)
            with sf.SoundFile(_checked_wav(dry)) as vocal:
                if (vocal.samplerate, vocal.channels, vocal.frames) != (44100, 2, native_frames):
                    raise RuntimeError("Stereo de-reverb did not preserve the vocal timing.")
                with sf.SoundFile(guide, "w", 48000, 2, subtype="FLOAT") as writer:
                    pending = frames
                    peak = 0.
                    for block in _resample_blocks(vocal, 48000, stop):
                        piece = block[:pending]
                        if len(piece):
                            peak = max(peak, float(np.abs(piece).max()))
                            writer.write(piece)
                            pending -= len(piece)
                    if pending > 1:
                        raise RuntimeError("Stereo de-reverb did not match the original vocal length.")
                    if pending:
                        writer.write([[0.0, 0.0]])

            gain = min(1., .98 / max(peak, .001))
            with sf.SoundFile(target, "w", 48000, 2, subtype="PCM_16") as writer:
                for block in sf.blocks(guide, blocksize=48000 * 8, dtype="float32", always_2d=True):
                    _check_cancel(stop)
                    writer.write(block * gain)
        report("cleanup", 100, "Stereo de-reverb is ready.")

    def enhance_vocal(self, source: Path, target: Path, report: Report, stop: threading.Event) -> None:
        from . import mossformer

        self._require(ENHANCEMENT_ENGINE, "cpu")
        mossformer.run_worker(self.runtime, self.models, "se", source, target, report, stop, self._base_env())

    def _clean_frcrn_legacy(self, source: Path, target: Path, report: Report, stop: threading.Event) -> None:
        self._require(FRCRN_ENGINE, "cpu")
        with wave.open(str(source), "rb") as guide:
            if (guide.getframerate(), guide.getnchannels(), guide.getsampwidth()) != (48000, 2, 2):
                raise RuntimeError("Prepare the vocal as a stereo 48 kHz PCM WAV before FRCRN cleanup.")
            frames = guide.getnframes()

        def observe(line: str) -> None:
            match = re.fullmatch(r"FRCRN_WINDOW (\d+) ([1-9]\d*)", line.strip())
            if match:
                number, total = map(int, match.groups())
                report("cleanup", min(99, number * 100 // total), f"Cleaning vocals with FRCRN ({number} of {total})")
            elif line.strip() == "FRCRN_HEADROOM":
                report("cleanup", 99, "Preserving headroom in the cleaned vocal")

        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        report("cleanup", 0, "Loading FRCRN vocal cleanup")
        with tempfile.TemporaryDirectory(prefix="frcrn-", dir=target.parent) as scratch:
            cleaned = Path(scratch) / "cleaned.wav"
            _run([str(self._python(FRCRN_ENGINE, "cpu")), "-B", str(Path(__file__).resolve()), "--frcrn-worker",
                  str(self._frcrn_assets()), str(source.resolve()), str(cleaned)],
                 cwd=Path(scratch), env=self._python_env(FRCRN_ENGINE, "cpu"), stop=stop,
                 label="FRCRN vocal cleanup", observe=observe)
            with wave.open(str(_checked_wav(cleaned)), "rb") as audio:
                if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getnframes()) != (48000, 2, 2, frames):
                    raise RuntimeError("FRCRN did not preserve the original vocal timing.")
            _check_cancel(stop)
            cleaned.replace(target)
        report("cleanup", 100, "Cleaned vocal is ready")

    def restore_vocal(self, engine: str, source: Path, target: Path, report: Report, stop: threading.Event) -> None:
        if engine == DEFAULT_RESTORATION:
            from . import mossformer
            self._require(engine, "cpu")
            mossformer.run_worker(self.runtime, self.models, "sr", source, target, report, stop, self._base_env())
            return
        module = self._restoration_module(engine)
        self._require(engine, "cpu")
        module.restore(source, target, **self._restoration_options(stop, report))

    def convert(self, source: Path, reference: Path, target: Path, spec: dict, report: Report, stop: threading.Event) -> None:
        if spec.get("accent_conversion") is True:
            self._convert_accent(source, reference, target, spec, report, stop)
            return
        engine = "seed-vc"
        requested_device = spec.get("device")
        device = self._device(engine, requested_device if requested_device in ("cpu", "cuda") else None)
        self._require(engine, device)
        model = self.models / engine
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        report("conversion", None, "Applying the selected voice to the singing guide")
        steps = 30
        semitone = int(spec.get("semitone_shift", 0))
        semitone = max(-12, min(12, semitone))
        section = 0
        last_step = 0

        def observe(line: str) -> bool:
            nonlocal section, last_step
            match = re.search(r"\|\s*(\d{1,3})/(\d{1,3})\s*\[", line)
            if not match:
                return False
            current, total = int(match[1]), int(match[2])
            advanced = section == 0 or current != last_step
            if current < last_step or section == 0:
                section += 1
            last_step = current
            report("conversion", None, f"Converting section {section} · {current} of {total} processing steps")
            return advanced

        with tempfile.TemporaryDirectory(prefix="voice-convert-", dir=target.parent) as scratch:
            directory = Path(scratch)
            invocation = ["-c", SEED_CPU_ENTRY] if device == "cpu" else ["inference.py"]
            _run([str(self._python(engine, device)), *invocation, "--source", str(source.resolve()),
                  "--target", str(reference.resolve()), "--output", str(directory), "--diffusion-steps", str(steps),
                  "--length-adjust", "1.0", "--inference-cfg-rate", "0.7", "--f0-condition", "True",
                  "--auto-f0-adjust", "False", "--semi-tone-shift", str(semitone),
                  "--fp16", "True" if device == "cuda" else "False", "--checkpoint", str(model / SEED_CHECKPOINT),
                  "--config", str(model / SEED_CONFIG)], cwd=self._seed_dir(), env=self._python_env(engine, device),
                 stop=stop, label="Seed-VC singing conversion", observe=observe,
                 timeout=21600, progress_timeout=720)
            source_name = source.name.split(".", 1)[0]
            reference_name = reference.name.split(".", 1)[0]
            expected = directory / f"vc_{source_name}_{reference_name}_1.0_{steps}_0.7.wav"
            _check_cancel(stop)
            _checked_wav(expected)
            report("conversion", None, "Checking the converted audio before export")
            _run([str(self._python(engine, device)), "-c", SEED_AUDIO_VALIDATION, str(expected)],
                 cwd=self._seed_dir(), env=self._python_env(engine, device), stop=stop,
                 label="Converted audio check", timeout=120)
            expected.replace(target)

    def _convert_accent(self, source: Path, reference: Path, target: Path, spec: dict,
                        report: Report, stop: threading.Event) -> None:
        device_request = spec.get("device")
        device = self._device(ACCENT_ENGINE, device_request if device_request in ("cpu", "cuda") else None)
        self._require(ACCENT_ENGINE, device)
        if not self.ffmpeg:
            raise RuntimeError("Set up FFmpeg in Mymio before using Polish accent conversion.")
        target = target.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        python = str(self._python(ACCENT_ENGINE, device))
        env = self._python_env(ACCENT_ENGINE, device)
        models = self.models / ACCENT_ENGINE
        report("conversion", None, "Loading the accent conversion tools")

        def observe(line: str) -> None:
            if line.startswith("Applying the Polish reference accent"):
                report("conversion", None, line.strip())
            match = re.search(r"\|\s*(\d{1,2})/25\s*\[", line)
            if match:
                report("conversion", None, f"Rendering the accent-adjusted audio ({match[1]} of 25 steps)")

        with tempfile.TemporaryDirectory(prefix="voice-accent-", dir=target.parent) as scratch:
            directory = Path(scratch)
            raw = directory / "accent.wav"
            _run([python, "-c", SEED_ACCENT_ENTRY, str(models), str(source.resolve()), str(reference.resolve()),
                  str(raw), device, str(spec.get("seed") or 0)], cwd=self._seed_dir(), env=env, stop=stop,
                 label="Seed-VC V2 Polish accent conversion", observe=observe)
            with wave.open(str(source), "rb") as guide, wave.open(str(_checked_wav(raw)), "rb") as converted:
                frames, rate = guide.getnframes(), guide.getframerate()
                ratio = (converted.getnframes() / converted.getframerate()) / (frames / rate)
            if not .75 <= ratio <= 1.25:
                raise RuntimeError("The accent model changed the clip's length too much. Try a shorter spoken phrase "
                                   "with less silence and a clear Polish recording.")
            report("conversion", None, "Checking the accent-adjusted audio and matching the clip length")
            aligned = directory / "aligned.wav"
            _run([self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(raw),
                  "-af", f"atempo={ratio:.8f},aresample={rate},apad,atrim=end_sample={frames}",
                  "-c:a", "pcm_s16le", str(aligned)], cwd=directory, env=env, stop=stop,
                 label="Polish accent timing alignment", timeout=120)
            _run([python, "-c", SEED_AUDIO_VALIDATION, str(_checked_wav(aligned))], cwd=directory,
                 env=env, stop=stop, label="Converted audio check", timeout=120)
            _check_cancel(stop)
            aligned.replace(target)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--frcrn-worker":
        raise SystemExit("Use the Akustia setup and vocal replacement tools.")
    _frcrn_worker(*(Path(argument) for argument in sys.argv[2:]))
