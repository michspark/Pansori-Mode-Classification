"""Central path resolution for the repo.

The audio corpus lives outside the repository and is located through an
environment variable so nothing is tied to one machine. The default assumes the
conventional sibling layout:

    <parent>/
    ├── PansoriModeClassification/    <- this repo
    └── Pansori_Data/                 <- PANSORI_DATA_ROOT

Override with an environment variable:

    export PANSORI_DATA_ROOT=/data/Pansori_Data

Scripts under scripts/ import this after putting the repo root on sys.path:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paths import REPO_ROOT, DATA_ROOT
"""

import os
from pathlib import Path

#: Repository root (the directory containing this file).
REPO_ROOT = Path(__file__).resolve().parent

#: Root of the Pansori corpus: audio and extracted features.
#: Not distributed with this repo -- see the README.
DATA_ROOT = Path(os.environ.get("PANSORI_DATA_ROOT", REPO_ROOT.parent / "Pansori_Data"))

#: Label directory shipped inside this repo.
LABEL_DIR = REPO_ROOT / "data" / "Label"

#: Split index files shipped inside this repo. Checkpoint config.yaml files
#: record the absolute split paths of the machine they were trained on, so
#: evaluation scripts read splits from here rather than from a checkpoint.
SPLITS_DIR = REPO_ROOT / "data" / "splits"

#: Default location for trained checkpoints (gitignored).
#: `bash scripts/download_weights.sh` fills it from the GitHub Release.
WEIGHTS_DIR = Path(os.environ.get("PANSORI_WEIGHTS_DIR", REPO_ROOT / "weights"))

#: The five supported representations and their released checkpoints, relative
#: to WEIGHTS_DIR. `version` is the single version-split model used for
#: inference; `song_stratified` holds the ten song-stratified fold runs.
CHECKPOINTS = {
    'mel': {           # mel spectrogram of the original (unseparated) mix
        'version':         'frame/Mel_Original_Version',
        'song_stratified': 'frame/Mel_Original_Song_Stratified',
        'bundle':          'mel',
    },
    'mel_sep': {       # mel spectrogram of the source-separated vocal
        'version':         'frame/Mel_Sep_Version',
        'song_stratified': 'frame/Mel_Sep_Stratified',
        'bundle':          'mel_sep',
    },
    'pesto': {         # PESTO f0 contour
        'version':         'frame/Pesto_Version',
        'song_stratified': 'frame/Pesto_Song_Stratified',
        'bundle':          'pesto',
    },
    'midi': {          # transcribed-MIDI piano roll
        'version':         'midi/MIDI_Version/23-43-24',
        'song_stratified': 'midi/MIDI_Song_Stratified',
        'bundle':          'midi',
    },
    'cmert': {         # CultureMERT-95M, layer 8
        'version':         'cmert/layer08_10k_version/layer08/'
                           '0803_0024_Audio_Original_CMERTClassifier_CMERTFrameDataset',
        'song_stratified': 'cmert/layer08_song_stratified',
        'bundle':          'cmert',
    },
}


def checkpoint_dir(rep: str, split: str = 'version') -> Path:
    """Absolute default checkpoint directory for a representation.

    Independent of the current working directory, so scripts work when launched
    from anywhere.
    """
    return WEIGHTS_DIR / CHECKPOINTS[rep][split]


def resolve_repo_path(path) -> Path:
    """A user-given path: absolute or relative to the CWD if it exists there,
    otherwise relative to the repo root (so `weights/...` works from anywhere)."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def require(path: Path, what: str) -> Path:
    """Fail loudly and early with a fixable message instead of a late KeyError.

    Most scripts here need data that is not in the repo; a missing corpus should
    say which env var to set, not surface 200 lines later as an empty glob.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{what} not found at: {path}\n"
            f"Set PANSORI_DATA_ROOT or create the path.\n"
            f"See the README section 'Expected data layout'."
        )
    return path


def load_run_config(path):
    """Load a checkpoint's config.yaml with its paths pointed at this machine.

    A saved config records the absolute data, label and split paths of the
    machine it was trained on (the release configs still name the old
    PansoriModeChangeDetection checkout). Keep only the corpus subdirectory
    name and re-root it under DATA_ROOT; labels and splits come from this repo.
    """
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(path)
    data = cfg.get('data')
    if data is not None:
        if data.get('data_dir'):
            data.data_dir = str(DATA_ROOT / Path(data.data_dir).name)
        if 'label_dir' in data:
            data.label_dir = str(LABEL_DIR)
    train = cfg.get('train')
    if train is not None:
        for key in ('version_split_dir', 'song_stratified_dir', 'shared_fold_dir'):
            if train.get(key):
                train[key] = str(SPLITS_DIR / Path(train[key]).name)
    return cfg
