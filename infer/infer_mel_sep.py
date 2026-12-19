"""Mode inference from a mel spectrogram of a source-separated vocal track.

Usage:
    python infer/infer_mel_sep.py path/to/song_vocal.wav

Default checkpoint: the released version-split model (see paths.CHECKPOINTS);
fetch it with `bash scripts/download_weights.sh mel_sep`. --run_dir overrides it.

Input must already be the separated vocal stem; this repo does not run source
separation. Use infer_mel.py for the original mix.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import build_parser, run_single_representation


if __name__ == '__main__':
    args = build_parser('mel_sep').parse_args()
    run_single_representation('mel_sep', args)
