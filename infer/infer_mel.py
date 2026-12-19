"""Mode inference from a mel spectrogram of the original (unseparated) mix.

Usage:
    python infer/infer_mel.py path/to/song.wav

Default checkpoint: the released version-split model (see paths.CHECKPOINTS);
fetch it with `bash scripts/download_weights.sh mel`. --run_dir overrides it.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import build_parser, run_single_representation


if __name__ == '__main__':
    args = build_parser('mel').parse_args()
    run_single_representation('mel', args)
