#!/bin/bash
set -e

# Song-stratified cross-validation for every supported representation, one
# after another.
#
# Usage:
#   ./run_all_modalities.sh                          # all 5 representations, all folds
#   ./run_all_modalities.sh --folds ch_1v2t,sg_1v2t  # specific folds only
#   ./run_all_modalities.sh --sleep 10               # longer GPU cooldown between folds
#
# Representations:
#   1. mel      — mel spectrogram, original mix      (Audio_Original/)
#   2. mel_sep  — mel spectrogram, separated vocal   (Audio/)
#   3. pesto    — PESTO f0 contour                   (Audio_pesto_output/)
#   4. midi     — transcribed-MIDI piano roll        (rosvot_midi/)
#   5. cmert    — CultureMERT-95M                    (Audio_Original/)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Forward any flags (--folds, --sleep, etc.) to each run_song_stratified.sh call
PASS_ARGS=("$@")

run_modality() {
    local label="$1"; shift
    echo ""
    echo "########################################"
    echo "  $label"
    echo "########################################"
    bash "$REPO_ROOT/scripts/run/run_song_stratified.sh" "$@" "${PASS_ARGS[@]}"
    echo "  $label complete."
}

run_modality "1/5  mel      (original mix)"    --config_name mel
run_modality "2/5  mel_sep  (separated vocal)" --config_name mel_sep
run_modality "3/5  pesto    (f0 contour)"      --config_name pesto
run_modality "4/5  midi     (piano roll)"      --config_name midi
run_modality "5/5  cmert    (CultureMERT)"     --config_name cmert

echo ""
echo "All modalities complete."
