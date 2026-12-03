"""Archive the compatibility patch applied to a clean, pinned Mymio source tree."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BASE = '3687ee26cde5833ed62211516ec608dd95be280a'


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python scripts/package_host.py <clean Mymio checkout>')
    checkout = Path(sys.argv[1]).resolve(strict=True)

    def git(*args, capture=False):
        return subprocess.run(['git', '-C', str(checkout), *args], check=True, capture_output=capture, text=True).stdout

    if git('rev-parse', 'HEAD', capture=True).strip() != BASE or git('status', '--porcelain', capture=True).strip():
        raise SystemExit(f'Use a clean checkout of Mymio {BASE}.')
    patch = ROOT / 'host' / 'mymio-akustia-host.patch'
    git('apply', '--index', '--check', str(patch))
    git('apply', '--index', str(patch))
    index = git('write-tree', capture=True).strip()
    destination = ROOT / 'dist' / 'mymio-akustia-host.zip'
    destination.parent.mkdir(exist_ok=True)
    git('archive', '--format=zip', '--prefix=mymio-akustia-host/', '-o', str(destination), index)
    print(destination)


if __name__ == '__main__':
    main()
