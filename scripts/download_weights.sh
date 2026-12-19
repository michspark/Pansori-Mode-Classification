#!/bin/bash
# Download the released checkpoints from GitHub Releases and unpack them under
# weights/ (or $PANSORI_WEIGHTS_DIR), where infer/, scripts/eval/ and
# scripts/ensemble/ look for them by default.
#
#   bash scripts/download_weights.sh                 # mel pesto midi (the ensemble)
#   bash scripts/download_weights.sh mel_sep cmert   # specific representations
#   bash scripts/download_weights.sh all             # all five (CMERT ~0.7 GB)
#   bash scripts/download_weights.sh cmert_song_stratified   # CMERT 10-fold (~2.4 GB)
#
# Each bundle holds the version-split model used for inference plus the ten
# song-stratified fold models. Archives are cached in release/ and checked
# against the release's SHA256SUMS.txt before they are unpacked.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_DIR="${PANSORI_WEIGHTS_DIR:-$REPO_ROOT/weights}"
CACHE_DIR="$REPO_ROOT/release"
BASE_URL="${PANSORI_RELEASE_URL:-https://github.com/michspark/Pansori-Mode-Classification/releases/download/v1.0}"

# representation -> release asset(s)
assets_for() {
    case "$1" in
        mel)                   echo "mel_weights.tar.gz" ;;
        mel_sep)               echo "mel_sep_weights.tar.gz" ;;
        pesto)                 echo "pesto_weights.tar.gz" ;;
        midi)                  echo "midi_weights.tar.gz" ;;
        cmert)                 echo "cmert_version_weights.tar.gz" ;;
        cmert_song_stratified) echo "cmert_song_stratified_weights_part1.tar.gz cmert_song_stratified_weights_part2.tar.gz" ;;
        *) return 1 ;;
    esac
}

if [ $# -eq 0 ]; then
    REPS=(mel pesto midi)
elif [ "$1" = "all" ]; then
    REPS=(mel mel_sep pesto midi cmert)
else
    REPS=("$@")
fi

# Validate every name before downloading anything.
for rep in "${REPS[@]}"; do
    if ! assets_for "$rep" > /dev/null; then
        echo "Unknown representation: $rep" >&2
        echo "Choose from: mel mel_sep pesto midi cmert cmert_song_stratified all" >&2
        exit 1
    fi
done

mkdir -p "$CACHE_DIR" "$WEIGHTS_DIR"
curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$CACHE_DIR/SHA256SUMS.txt"

for rep in "${REPS[@]}"; do
    for asset in $(assets_for "$rep"); do
        archive="$CACHE_DIR/$asset"
        if [ ! -f "$archive" ]; then
            echo "Downloading $asset ..."
            curl -fL --progress-bar "$BASE_URL/$asset" -o "$archive.part"
            mv "$archive.part" "$archive"
        fi
        ( cd "$CACHE_DIR" && grep " \./$asset\$\|  $asset\$" SHA256SUMS.txt | sha256sum -c --quiet - ) \
            || { echo "Checksum mismatch for $asset; delete $archive and retry." >&2; exit 1; }
        # Archives carry a leading weights/ prefix; strip it so the files land
        # under $WEIGHTS_DIR even when that is not <repo>/weights.
        tar xzf "$archive" -C "$WEIGHTS_DIR" --strip-components=1
        echo "  unpacked $asset -> $WEIGHTS_DIR"
    done
done

echo
echo "Done. Try:"
echo "  python infer/infer_ensemble.py --mel song.wav --pesto song.f0.csv --midi song.mid"
