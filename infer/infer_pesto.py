"""Mode inference from a PESTO f0 contour CSV.

Usage:
    python infer/infer_pesto.py path/to/song.f0.csv

Default checkpoint: the released version-split model (see paths.CHECKPOINTS);
fetch it with `bash scripts/download_weights.sh pesto`. --run_dir overrides it.

The CSV needs `frequency` (Hz) and `confidence` columns at 100 Hz (PESTO's
default 10 ms step). Tonic normalisation is applied here, so a raw PESTO output
file works as-is.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import build_parser, run_single_representation


if __name__ == '__main__':
    args = build_parser('pesto').parse_args()
    run_single_representation('pesto', args)
