#!/usr/bin/env bash
# Compare a fresh build with one made immediately after building the rc5 wheel.
# Run from the repository root with Git history and the build frontend installed.
set -euo pipefail
candidate=$(git rev-parse HEAD)
base=929d52bb4234fd09f7d0c117136c25a7bafb5da7
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

build() {
    (cd "$1" && python -m build --no-isolation --sdist --wheel --outdir "$2")
}

for mode in clean incremental; do
    git clone --quiet --no-local . "$work/$mode"
    if [[ $mode == incremental ]]; then
        git -C "$work/$mode" checkout --quiet --detach "$base"
        build "$work/$mode" "$work/baseline"
    fi
    git -C "$work/$mode" checkout --quiet --detach "$candidate"
    build "$work/$mode" "$work/$mode-dist"
done

# Compare uncompressed members, ignoring container timestamps and ownership.
python - "$work/clean-dist" "$work/incremental-dist" <<'PY'
from pathlib import Path
import sys
import tarfile
import zipfile


def members(archive):
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            return {name: wheel.read(name) for name in wheel.namelist()}
    with tarfile.open(archive) as source:
        return {
            entry.name: (entry.type, entry.linkname, source.extractfile(entry).read() if entry.isfile() else None)
            for entry in source
        }


clean, incremental = map(Path, sys.argv[1:])
for pattern in ("*.whl", "*.tar.gz"):
    reference, = clean.glob(pattern)
    rebuilt, = incremental.glob(pattern)
    expected, actual = members(reference), members(rebuilt)
    differences = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if differences:
        raise SystemExit(f"{rebuilt.name}: incremental build differs: {differences}")
    print(f"{rebuilt.name}: all {len(expected)} members match")
PY
