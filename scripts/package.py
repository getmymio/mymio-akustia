"""Build the Akustia archive used by Mymio's extension manager."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ('backend/akustia_runtime.py', 'backend/adapters.py',
           'backend/restoration_apollo.py', 'backend/restoration_storm.py', 'backend/vocal_gain.py',
           'backend/quick_video.py', 'backend/quick_video_reactive.py', 'backend/lyric_overlay.py', 'backend/lyric_timing.py',
           'backend/mossformer.py', 'backend/mossformer_sources.py', 'backend/vocal_split.py', 'backend/pitch_shift.py',
           'backend/vocal_masks.py',
           'backend/ace018.py', 'backend/ace018_assets.py', 'backend/ace018_worker.py', 'backend/ace018_formatter.py',
           'backend/music_transform.py', 'backend/music_transform_inference.py', 'backend/conditioning.py',
           'backend/lrc.py', 'backend/mastering_flow.py', 'backend/mastering_sonic.py')


def main():
    site = ROOT / 'site'
    required = ('mymio-extension.json', 'LICENSE', 'site/index.html', *PRIVATE)
    if not all((ROOT / part).is_file() for part in required):
        raise SystemExit('The Akustia package is missing a required entry point.')
    destination = ROOT / 'dist' / 'akustia.zip'
    destination.parent.mkdir(exist_ok=True)
    with ZipFile(destination, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        files = {}
        for part in ('mymio-extension.json', *PRIVATE):
            archive.write(ROOT / part, part)
            if part in PRIVATE:
                files[part] = sha256((ROOT / part).read_bytes()).hexdigest()
        archive.write(ROOT / 'LICENSE', 'site/LICENSE')
        files['site/LICENSE'] = sha256((ROOT / 'LICENSE').read_bytes()).hexdigest()
        for path in sorted(site.rglob('*')):
            if path.is_symlink():
                raise SystemExit(f'Build sources must be regular files: {path}')
            if path.is_file():
                name = path.relative_to(ROOT).as_posix()
                archive.write(path, name)
                files[name] = sha256(path.read_bytes()).hexdigest()
        archive.writestr('backend/package-files.json', json.dumps(files, sort_keys=True))
    print(destination)


if __name__ == '__main__':
    main()
