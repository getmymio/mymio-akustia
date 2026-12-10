"""Build the Akustia archive used by Mymio's extension manager."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ('backend/akustia_runtime.py', 'backend/adapters.py',
           'backend/restoration_apollo.py', 'backend/restoration_storm.py', 'backend/vocal_gain.py',
           'backend/quick_video.py', 'backend/quick_video_reactive.py', 'backend/lyric_overlay.py', 'backend/lyric_timing.py',
           'backend/mossformer.py', 'backend/mossformer_sources.py', 'backend/vocal_split.py', 'backend/pitch_shift.py')


def main():
    site = ROOT / 'site'
    required = ('mymio-extension.json', 'LICENSE', 'site/index.html', *PRIVATE)
    if not all((ROOT / part).is_file() for part in required):
        raise SystemExit('The Akustia package is missing a required entry point.')
    destination = ROOT / 'dist' / 'akustia.zip'
    destination.parent.mkdir(exist_ok=True)
    with ZipFile(destination, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for part in ('mymio-extension.json', *PRIVATE):
            archive.write(ROOT / part, part)
        archive.write(ROOT / 'LICENSE', 'site/LICENSE')
        for path in sorted(site.rglob('*')):
            if path.is_symlink():
                raise SystemExit(f'Build sources must be regular files: {path}')
            if path.is_file():
                archive.write(path, path.relative_to(ROOT).as_posix())
    print(destination)


if __name__ == '__main__':
    main()
