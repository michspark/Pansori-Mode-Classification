"""Mode inference from CultureMERT-95M (layer 8) features.

Usage:
    python infer/infer_cmert.py path/to/song.wav

Default checkpoint: the released version-split model (see paths.CHECKPOINTS);
fetch it with `bash scripts/download_weights.sh cmert`. --run_dir overrides it.

Downloads ntua-slp/CultureMERT-95M from the Hugging Face Hub on first run; the
checkpoint is ~250 MB, so this is the heaviest representation to run.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import build_parser, run_single_representation


if __name__ == '__main__':
    args = build_parser('cmert').parse_args()
    run_single_representation('cmert', args)
