"""Publish the release checksums as a downloadable GitHub asset."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAMES = ('akustia.zip', 'mymio-akustia-host.zip', 'akustia-ace-windows-x64.zip')


def main():
    version = json.loads((ROOT / 'mymio-extension.json').read_text(encoding='utf-8'))['version']
    tag = 'v' + version
    assets = []
    for name in NAMES:
        path = ROOT / 'dist' / name
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        assets.append({
            'name': name,
            'browser_download_url': f'https://github.com/getmymio/mymio-akustia/releases/download/{tag}/{name}',
            'size': path.stat().st_size,
            'digest': 'sha256:' + digest,
        })
    data = {'tag_name': tag, 'draft': False, 'prerelease': False, 'assets': assets}
    (ROOT / 'dist' / 'akustia-release.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
