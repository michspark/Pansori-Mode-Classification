"""Mode inference from a transcribed-MIDI piano roll.

Usage:
    python infer/infer_midi.py path/to/song.mid

Default checkpoint: the released version-split model (see paths.CHECKPOINTS);
fetch it with `bash scripts/download_weights.sh midi`. --run_dir overrides it.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import build_parser, run_single_representation


if __name__ == '__main__':
    args = build_parser('midi').parse_args()
    run_single_representation('midi', args)
