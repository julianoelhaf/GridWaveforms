#!/usr/bin/env bash
# Create a receipt at build time or verify a downloaded bundle before using it.
set -euo pipefail
mode=${1:?usage: distribution_checksums.sh record|verify DIRECTORY COMMIT [RECEIPT_SHA256]}
cd "${2:?missing distribution directory}"
commit=${3:?missing source commit}
[[ $commit =~ ^[0-9a-f]{40}$ ]]
shopt -s nullglob dotglob
wheels=(*.whl)
sources=(*.tar.gz)
if (( ${#wheels[@]} != 1 || ${#sources[@]} != 1 )); then
    echo "Expected one wheel and one source archive" >&2
    exit 1
fi
files=("${wheels[0]}" "${sources[0]}")
for file in "${files[@]}"; do
    [[ -f $file && ! -L $file ]]
done

# macOS also ships a non-GNU sha256sum with different verification flags.
# Use Perl's shasum there to read the Linux build receipt.
sha=(sha256sum)
if [[ $(uname -s) == Darwin ]] || ! command -v sha256sum >/dev/null; then
    sha=(shasum -a 256)
fi

case "$mode" in
    record)
        entries=(*)
        (( ${#entries[@]} == 2 ))
        printf '%s\n' "$commit" > SOURCE_COMMIT
        "${sha[@]}" -- SOURCE_COMMIT "${files[@]}" > SHA256SUMS
        "${sha[@]}" SHA256SUMS | cut -d' ' -f1
        ;;
    verify)
        entries=(*)
        (( ${#entries[@]} == 4 ))
        digest=${4:?missing build-time SHA-256 of SHA256SUMS}
        [[ $digest =~ ^[0-9a-f]{64}$ && -f SHA256SUMS && ! -L SHA256SUMS && -f SOURCE_COMMIT && ! -L SOURCE_COMMIT ]]
        actual_digest=$("${sha[@]}" SHA256SUMS | cut -d' ' -f1)
        [[ $actual_digest == "$digest" ]]
        cmp SOURCE_COMMIT <(printf '%s\n' "$commit")
        # Recompute from the actual filenames so renamed or unlisted archives also fail.
        "${sha[@]}" -- SOURCE_COMMIT "${files[@]}" | cmp SHA256SUMS -
        ;;
    *) echo "Expected record or verify" >&2; exit 2 ;;
esac
