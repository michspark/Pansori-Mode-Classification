# Frame-Level Pansori Mode Classification with Complementary Audio Representations

**Sangheon Park, Seonguk Ju, Suin Chung, Danbinaerin Han, Dasaem Jeong**

The official implementation of the paper *"Frame-Level Pansori Mode Classification with Complementary Audio Representations"*.

[**Paper**](#) &nbsp;|&nbsp;
[**Demo**](https://michspark.github.io/pansori_demo/) &nbsp;|&nbsp;
[**Weights**](https://github.com/michspark/Pansori-Mode-Classification/releases/tag/v1.0)
<!-- TODO(camera-ready): paper / arXiv links -->

[![Code License: MIT](https://img.shields.io/badge/code%20license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](requirements.txt)
<!-- TODO(camera-ready): arXiv badge -->

The model labels every frame of a pansori recording with the mode (조) being
sung, so mode changes fall out of the frame sequence rather than being predicted
directly.

The default model is a **soft-voting ensemble of three representations**: a
mel spectrogram of the original mix, a PESTO f0 contour, and a transcribed-MIDI
piano roll. Each stream runs at its own frame rate (31.25 / 20 / 10 fps); the
ensemble pools every stream onto the slowest one and averages the class
probabilities.

| Representation | Key | Input | Model | Frame rate |
|---|---|---|---|---|
| Mel spectrogram, original mix | `mel` | `.wav` (original recording) | `Conv2DGRU` | 31.25 fps |
| PESTO f0 contour | `pesto` | `.f0.csv` from PESTO | `Conv1DGRU` | 20 fps |
| Transcribed MIDI | `midi` | `.mid` (piano roll, 128 bins) | `Conv2DGRU` | 10 fps |
| Mel spectrogram, separated vocal | `mel_sep` | `.wav` (separated vocal stem) | `Conv2DGRU` | 31.25 fps |
| CultureMERT-95M (layer 8) | `cmert` | `.wav` (original recording) | `CMERTClassifier` | 75 fps |

The first three make up the ensemble. All five can also be run on their own.

**Classes.** Five frame labels; 경드름 / 설렁제 / 평조 are folded into 우조, and
`Unknown` is ignored by the loss (`ignore_index: 0`).

| id | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| | Unknown | 우조 (ujo) | 계면조 (gyemyeonjo) | 아니리 (aniri) | 창조 (changjo) |

---

## Quick start: run the ensemble on a recording

### 1 · Install

```bash
git clone https://github.com/michspark/Pansori-Mode-Classification.git
cd Pansori-Mode-Classification
python3 -m venv .venv && source .venv/bin/activate

# torch is pinned to a CUDA 11.8 build, so the torch index is required --
# a bare `pip install -r requirements.txt` will NOT resolve it
pip install -r requirements.txt \
    --index-url https://download.pytorch.org/whl/cu118 \
    --extra-index-url https://pypi.org/simple
```

CPU-only: drop the `+cu118` suffixes from the `torch` / `torchaudio` /
`torchvision` pins and install from PyPI normally. Tested with Python 3.10 and
3.13, PyTorch 2.5.0 (CUDA 11.8).

### 2 · Download the checkpoints

```bash
bash scripts/download_weights.sh            # mel + pesto + midi (the ensemble, ~150 MB)
bash scripts/download_weights.sh all        # + mel_sep and cmert (~0.9 GB)
```

The script fetches the [GitHub Release](https://github.com/michspark/Pansori-Mode-Classification/releases/tag/v1.0)
assets, checks their SHA-256, and unpacks them into `weights/`. Every script
finds them there by default, from any working directory.

### 3 · Prepare the three inputs

Each modality reads a different file for the same song:

| Flag | File | How it was made for the training corpus |
|---|---|---|
| `--mel` | the original recording (`.wav`/`.mp3`/`.flac`) | as is |
| `--pesto` | f0 contour CSV with `frequency` + `confidence` columns at 100 Hz | [PESTO](https://github.com/SonyCSLParis/pesto) (`pesto vocals.wav`, default 10 ms step) on the separated vocal |
| `--midi` | transcribed MIDI | [ROSVOT](https://github.com/RickyL-2000/ROSVOT) on the separated vocal |

Vocals were separated with Demucs (`python -m demucs --two-stems=vocals song.wav`).
The f0 contour is tonic-normalised inside the inference code, so a raw PESTO CSV
works as is. `pesto-pitch` is in `requirements.txt`; Demucs and ROSVOT are not.

### 4 · Run

```bash
python infer/infer_ensemble.py \
    --mel song.wav --pesto song_vocal.f0.csv --midi song_vocal.mid
```

By default the given modalities are weighted equally (a plain average); set
other weights with `--weights W_MEL W_PESTO W_MIDI`. Any subset of the three
inputs works, and the weights renormalise over the ones given:

```bash
python infer/infer_ensemble.py --mel song.wav --midi song_vocal.mid
```

Output goes to `outputs/infer/<song>_ensemble.csv`, one row per frame at the
slowest given modality's rate (10 fps when MIDI is given):
`frame, time_sec, pred_id, pred_label`, plus a `prob_<class>` column for each
class. The contiguous mode segments are also printed. `--keep_individual` also
writes each modality's own CSV; `--out` changes the directory.

To cut the sung stretches out of the frame predictions, see
`infer/export_segments.py`.

---

## Per-modality inference

One script per representation, each defaulting to that representation's
released version-split checkpoint:

```bash
python infer/infer_mel.py      song.wav             # mel, original mix
python infer/infer_pesto.py    song_vocal.f0.csv    # PESTO f0
python infer/infer_midi.py     song_vocal.mid       # transcribed MIDI
python infer/infer_mel_sep.py  song_vocal.wav       # mel, separated vocal
python infer/infer_cmert.py    song.wav             # CultureMERT (downloads the backbone on first run)
```

Each writes `outputs/infer/<song>_<rep>.csv` in the same schema as the ensemble.
Inputs may be files or directories (searched recursively). Options shared by all
scripts:

| Option | Meaning |
|---|---|
| `--run_dir DIR` | use a different checkpoint, e.g. one you trained |
| `--fold N` | pick fold *N* from a run directory with several folds |
| `--out DIR` | output directory (default `outputs/infer`) |
| `--device cpu` | force CPU |

Every feature setting (sample rate, hop, window, f0 threshold, ...) is read from
the `config.yaml` saved next to the checkpoint, never from defaults in the
inference code. `python infer/_check_parity.py` asserts that the standalone
feature extractors in `infer/features.py` match `datasets.py` numerically (it
needs the corpus).

---

## Checkpoints

`scripts/download_weights.sh <key ...>` fetches any of these. Each bundle holds
the version-split model used for inference and the ten song-stratified fold
models used for evaluation. Each run directory has `fold{N}_best_model.pt` next
to the `config.yaml` it was trained with.

| Key | Release asset | Version split (inference default) | Song-stratified (10 folds) |
|---|---|---|---|
| `mel` | `mel_weights.tar.gz` (9 MB) | `weights/frame/Mel_Original_Version` | `weights/frame/Mel_Original_Song_Stratified` |
| `pesto` | `pesto_weights.tar.gz` (35 MB) | `weights/frame/Pesto_Version` | `weights/frame/Pesto_Song_Stratified` |
| `midi` | `midi_weights.tar.gz` (97 MB) | `weights/midi/MIDI_Version/23-43-24` | `weights/midi/MIDI_Song_Stratified` |
| `mel_sep` | `mel_sep_weights.tar.gz` (9 MB) | `weights/frame/Mel_Sep_Version` | `weights/frame/Mel_Sep_Stratified` |
| `cmert` | `cmert_version_weights.tar.gz` (707 MB) | `weights/cmert/layer08_10k_version/...` | key `cmert_song_stratified`, two assets of 1.2 GB each |

The default paths are defined in one place, `CHECKPOINTS` in `paths.py`.
The MIDI checkpoints come from an earlier standalone repo and have no
`config.yaml`; `configs/frame/midi.yaml` is used in its place.

---

## Paths and environment variables

Nothing is tied to one machine. All repo-internal paths are resolved from the
repository root, so scripts can be launched from any directory.

| Variable | Default | Used for |
|---|---|---|
| `PANSORI_DATA_ROOT` | `../Pansori_Data` (sibling of the repo) | the audio corpus, for training and evaluation |
| `PANSORI_WEIGHTS_DIR` | `<repo>/weights` | where checkpoints are downloaded to and read from |

Relative paths given on the command line (`--run_dir weights/...`) are taken
from the current directory if they exist there, and from the repo root
otherwise.

---

## Evaluating on the corpus

### Data

**The audio corpus is not distributed with this repo.** The repo ships the
annotations (`data/Label/label.{csv,json}`, 395 recordings / 3,667 labeled
segments) and the split index files (`data/splits/`). Point
`PANSORI_DATA_ROOT` at your copy of the corpus:

```bash
export PANSORI_DATA_ROOT=/path/to/Pansori_Data
```

```
Pansori_Data/
├── Audio_Original/         wav, original mix                (mel, cmert)
├── Audio/                  wav, Demucs-separated vocal      (mel_sep)
├── Audio_pesto_output/     PESTO f0 CSVs, one per recording (pesto)
└── rosvot_midi/            ROSVOT .mid, one per recording   (midi)
```

```
data/splits/
├── pansori_version_split/  train.txt / val.txt / test.txt        (selection: Version)
├── song_stratified/        ch_1.txt, ch_2.txt, hb_1.txt, ...     (selection: SongStratified)
└── pansori_random_fold/    fold_01.txt .. fold_10.txt            (selection: SharedFold)
```

**Which recordings are used.** `data/Label/label.csv` lists every annotated
recording (`hash_key`, `filename` = `<track>-<singer>-<piece>`, duration and
segment labels). Each split file has one recording per line
(`<hash_key>-<track>-<singer>-<piece>`), so it shows exactly which recordings
go into train, val and test. [`docs/version_split.txt`](docs/version_split.txt)
and [`docs/song_stratified.txt`](docs/song_stratified.txt) give the same lists
in readable form, grouped by split and fold.

**Filename convention matters.** Every audio, contour, and MIDI file must begin
with the `hash_key` from `data/Label/label.csv`, followed by `-`:

```
608e81d1-01-김일구-적벽가_군사들이_싸움타령_하는데.f0.csv
^^^^^^^^ hash_key
```

Every loader keys off `filename.split("-")[0]`, so a file whose name does not
start with a known hash is **silently skipped**: a whole directory named the
wrong way loads as zero rows rather than raising.
`preproc/add_hash_to_filenames.py` assigns these prefixes;
`preproc/downsample.py` resamples to 16 kHz and `preproc/make_pitch_shift.py`
builds the augmentation corpus.

Evaluation scripts load a checkpoint's `config.yaml` through
`paths.load_run_config()`, which re-roots its data, label and split paths onto
`PANSORI_DATA_ROOT` and this repo. The saved paths are those of the training
machine.

"Test" throughout this repo means the **Version Test (VT) split**, not software
tests. Split membership and what each protocol holds out:
[`docs/splits.md`](docs/splits.md).

### Ensemble (mel + PESTO + MIDI)

```bash
# version split: prints the ensemble and each modality alone
# (masked accuracy, per-class accuracy, macro / per-class F1); equal weights by default
python scripts/ensemble/ensemble_vt_mel_pesto_midi.py

# trying other weights: choose them on the validation split, report test once
python scripts/ensemble/ensemble_vt_mel_pesto_midi.py --split val --weights 0.4 0.2 0.4

# song-stratified 10-fold: fold k's models score fold k's test set
python scripts/ensemble/ensemble_inference_song_stratified.py
python scripts/ensemble/ensemble_inference_song_stratified.py --folds 1 2 3 --no_posteriors
```

The two scripts take `--weights` in different orders: the version-split script
uses mel, PESTO, MIDI, while the song-stratified one uses mel, MIDI, PESTO.
Song-stratified results are written to `outputs/ensemble_song_stratified/`
(per-fold metrics, segment CSVs, VT frame predictions, a text summary).

### Single modality

```bash
# version split: re-run evaluate_test() from a checkpoint
python scripts/eval/run_test_only.py --model_dir weights/frame/Mel_Original_Version
python scripts/eval/run_test_only.py --model_dir weights/frame/Pesto_Version
python scripts/eval/run_test_only.py --model_dir weights/frame/Mel_Sep_Version

# song-stratified: VT frame accuracy, VT F1, and pooled 10-fold metrics
python scripts/eval/run_vt_accuracy.py         --strat_dir weights/frame/Mel_Sep_Stratified
python scripts/eval/run_song_strat_vt_f1.py    --strat_dir weights/frame/Pesto_Song_Stratified
python scripts/eval/pooled_eval_song_stratified.py --strat_dir weights/cmert/layer08_song_stratified
```

`ensemble_vt_mel_pesto_midi.py` already reports mel, PESTO and MIDI alone on the
version split. MIDI is not covered by the `scripts/eval/` scripts, because its
checkpoints lack the `config.yaml` they load.

---

## Training

Run `train.py` with one config per representation. It switches to the repo
root itself, so the relative paths in `configs/` resolve wherever it is
launched from.

```bash
python train.py --config-name mel       # mel, original mix   (Audio_Original/)
python train.py --config-name mel_sep   # mel, separated vocal (Audio/)
python train.py --config-name pesto     # PESTO f0             (Audio_pesto_output/)
python train.py --config-name midi      # MIDI piano roll      (rosvot_midi/)
python train.py --config-name cmert     # CultureMERT          (Audio_Original/)

# segment-level variants (one label per 30 s window)
python train.py --config-path configs/segment --config-name pesto
```

- CLI dotted overrides take precedence over the YAML files, e.g.
  `python train.py --config-name mel train.num_iterations=5000 train.target_folds=[1]`.
- Checkpoints and the resolved `config.yaml` land in
  `weights/<frame|cmert>/<MMDD_HHMM>_<data>_<model>_<dataset>/`. Pass that
  directory to any `infer/` script with `--run_dir`.
- W&B is on by default; `WANDB_MODE=disabled` turns it off.
- `--config-name cmert` downloads `ntua-slp/CultureMERT-95M` from the Hugging
  Face Hub on first run.

**Cross-validation strategy:** set `train.selection`.

| Value | Split source |
|---|---|
| `Version` | `data/splits/pansori_version_split`: held-out **Version Test** set, i.e. different recordings of the same pieces |
| `SongStratified` | `data/splits/song_stratified`: 10 folds stratified by song; no song spans train and test |
| `SharedFold` | `data/splits/pansori_random_fold`: fixed 10-fold split shared across modalities |
| `KFold` | k-fold over hash keys, computed in-process |
| `RandomSplit` | single random train/val/test split |

Batch drivers:

```bash
bash scripts/run/run_song_stratified.sh --config_name pesto   # all 10 song-stratified folds
bash scripts/run/run_all_modalities.sh                        # all five representations
bash scripts/run/run_layer_ablation.sh                        # CultureMERT layer 1..12 ablation
```

---

## Other tools

- **Figures:** `python scripts/figures/make_example_figure.py` and
  `make_pattern_figure.py`. They need the checkpoints and read audio from
  `$PANSORI_DATA_ROOT/Audio_Original`.
- **Viewer:** `bash viewer/run.sh` serves a FastAPI posteriorgram browser for
  ensemble predictions on `http://localhost:7861`. It reads audio, f0 and MIDI
  from `$PANSORI_DATA_ROOT/pansori_inf_{separated,f0,midi}`.
  `TUNNEL=1 bash viewer/run.sh` also exposes it publicly through a Cloudflare
  Tunnel, together with the audio it serves.
- **Release bundles:** `bash scripts/make_release_bundles.sh` rebuilds the
  release assets from `weights/`.

---

## Directory layout

```
train.py                  # Hydra training entry point
datasets.py               # one dataset class per representation
trainers.py               # FrameTrainer / SegmentTrainer: CV splits, eval, W&B
losses.py                 # FocalLoss (alpha=1, gamma=0 reduces to cross-entropy)
paths.py                  # PANSORI_DATA_ROOT / PANSORI_WEIGHTS_DIR, checkpoint registry
models/                   # Conv2DGRU, Conv1DGRU, CMERTClassifier
configs/frame/            # mel, mel_sep, pesto, midi, cmert
configs/segment/          # segment-level mel_sep, pesto
infer/                    # inference on your own files (ensemble + per modality)
scripts/
    download_weights.sh   # fetch release checkpoints into weights/
    eval/                 # evaluation of saved checkpoints on the corpus
    ensemble/             # cross-modality soft voting on the corpus
    figures/              # paper figures
    run/                  # batch training / ensemble drivers
preproc/                  # corpus preparation (downsample, pitch shift, hash naming)
viewer/                   # FastAPI posteriorgram viewer
notebooks/                # exploratory notebooks
data/Label/               # annotations
data/splits/              # split index files

weights/                  # checkpoints (gitignored)
outputs/                  # inference and evaluation outputs (gitignored)
```

---

## Citation

```bibtex
% TODO(camera-ready): replace with the final BibTeX entry
@inproceedings{TODO,
  title     = {TODO(camera-ready): paper title},
  author    = {TODO(camera-ready): author list},
  booktitle = {TODO(camera-ready): venue},
  year      = {2026},
}
```

## License

[MIT](LICENSE). The license covers the code only; the pansori recordings are not
distributed here and carry their own terms.
