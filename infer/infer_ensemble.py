"""Soft-voting ensemble inference: mel (original mix) + PESTO f0 + MIDI.

This is the default way to run the model on your own recordings. Given one
song's audio, f0 contour and transcribed MIDI, it runs each modality's
version-split checkpoint, aligns every stream onto the slowest frame rate, and
averages the class probabilities:

    python infer/infer_ensemble.py \\
        --mel   song.wav \\
        --pesto song.f0.csv \\
        --midi  song.mid

By default every modality given gets the same weight (a plain average);
--weights sets them explicitly. Any subset works -- pass only what you have:

    python infer/infer_ensemble.py --mel song.wav --midi song.mid

Alignment target is the slowest modality present (MIDI at 10 fps if included,
otherwise PESTO at 20 fps, otherwise mel at 31.25 fps). Everything is pooled
onto that rate before voting, which is why the per-modality models are all
trained on exact 30 s windows.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (CLASSES, FALLBACK_CONFIG, REPO_ROOT, align_to_fps, checkpoint_dir,
                     clean_stem, default_device, feature_kwargs, fps_for, load_run,
                     sliding_inference, summarise, window_frames_for, write_predictions)
from features import EXTRACTORS

#: Ensemble members, in --weights order.
ENSEMBLE = ('mel', 'pesto', 'midi')

INPUT_HELP = {
    'mel':   'audio file (.wav/.mp3/.flac), original mix',
    'pesto': 'PESTO f0 CSV (frequency + confidence at 100 Hz)',
    'midi':  'transcribed MIDI file (.mid)',
}


def main():
    import argparse
    p = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    for rep in ENSEMBLE:
        p.add_argument(f'--{rep}', metavar='FILE', default=None, help=INPUT_HELP[rep])
    for rep in ENSEMBLE:
        p.add_argument(f'--{rep}_dir', metavar='DIR', default=str(checkpoint_dir(rep)),
                       help=f'{rep} checkpoint run directory (default: released version-split model)')
    p.add_argument('--weights', nargs='+', type=float, default=None,
                   help='one weight per given modality, in the order mel, pesto, midi '
                        '(default: equal weights). Renormalised to sum to 1.')
    p.add_argument('--out', default='outputs/infer')
    p.add_argument('--name', default=None, help='output stem (default: from the first input)')
    p.add_argument('--fold', type=int, default=None)
    p.add_argument('--device', default=default_device())
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--keep_individual', action='store_true',
                   help='also write each modality\'s own per-frame CSV')
    args = p.parse_args()

    active = [r for r in ENSEMBLE if getattr(args, r) is not None]
    if not active:
        p.error("no input given. Pass at least one of --mel, --pesto, --midi")

    if args.weights:
        if len(args.weights) != len(active):
            raise SystemExit(f"--weights needs {len(active)} values for {active}, "
                             f"got {len(args.weights)}")
        w = np.array(args.weights, dtype=np.float32)
    else:
        w = np.ones(len(active), dtype=np.float32)
    w = w / w.sum()

    stem = args.name or clean_stem(getattr(args, active[0]))
    out_dir = Path(args.out)
    print(f"  modalities : {', '.join(f'{r}({wi:.3f})' for r, wi in zip(active, w))}")

    # ── run each modality at its native rate ─────────────────────────────────
    per_rep = {}
    for rep in active:
        path = Path(getattr(args, rep))
        run_dir = getattr(args, f'{rep}_dir')
        extractor, suffixes = EXTRACTORS[rep]
        if path.suffix.lower() not in suffixes:
            raise SystemExit(f"--{rep} expects {suffixes}, got {path.name}")
        model, cfg, ckpt = load_run(
            run_dir, args.device, args.fold,
            fallback_config=REPO_ROOT / FALLBACK_CONFIG[rep],
            rep=rep)
        feat = extractor(path, **feature_kwargs(rep, cfg.dataset.params))
        fps = fps_for(rep, cfg.dataset.params)
        win = window_frames_for(rep, cfg.dataset.params)
        probs = sliding_inference(model, feat, win, args.device)
        per_rep[rep] = (probs, fps)
        print(f"  {rep:7s} {path.name:36s} -> {probs.shape[0]:6d} frames @ {fps:.4g} fps")
        if args.keep_individual:
            write_predictions(probs, fps, out_dir / f'{stem}_{rep}.csv', path)
        del model

    # ── align every stream onto the slowest present, then vote ───────────────
    target = min(active, key=lambda r: per_rep[r][1])
    dst_fps, dst_len = per_rep[target][1], per_rep[target][0].shape[0]
    print(f"  aligning to {target} @ {dst_fps:.4g} fps ({dst_len} frames)")

    ens = np.zeros((dst_len, len(CLASSES)), dtype=np.float32)
    for rep, wi in zip(active, w):
        pr, src_fps = per_rep[rep]
        a = pr if rep == target else align_to_fps(pr, src_fps, dst_len, dst_fps)
        ens += wi * a

    out_csv = out_dir / f'{stem}_ensemble.csv'
    df = write_predictions(ens, dst_fps, out_csv, stem)
    print(f"\n  ensemble -> {out_csv}")
    if not args.quiet:
        summarise(df, dst_fps, 'ensemble')


if __name__ == '__main__':
    main()
