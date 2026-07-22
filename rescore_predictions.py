"""Re-score Tara's published per-utterance predictions under any normalizer.

Each file in predictions/ holds {"refs": [...], "hyps": [...], "durs": [...]} in dataset
row order (row i = i-th row of the benchmark dataset), so anyone can recompute WER under
an alternate normalizer, or inspect individual errors, without re-decoding.

  python rescore_predictions.py                          # all benchmarks, canonical normalizer
  python rescore_predictions.py --benchmark=kathbath
  python rescore_predictions.py --normalizer=explicit
  python rescore_predictions.py --keep_long              # score >30s clips too

To plug in your own normalizer, edit MY_NORMALIZER below and pass --normalizer=custom.
"""
import argparse
import glob
import json
import os

import normalizer as N


def MY_NORMALIZER(text: str) -> str:
    """Replace with your own normalizer and run with --normalizer=custom."""
    return N.normalize_category(text)


NORMALIZERS = {
    "category": N.normalize_category,
    "explicit": N.normalize_explicit,
    "custom": MY_NORMALIZER,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=None, help="one benchmark name (default: all)")
    ap.add_argument("--normalizer", default="category", choices=list(NORMALIZERS))
    ap.add_argument("--keep_long", action="store_true", help="also score clips > 30 s")
    args = ap.parse_args()

    nf = NORMALIZERS[args.normalizer]
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions")
    files = sorted(glob.glob(os.path.join(here, f"{args.benchmark or '*'}.json")))
    if not files:
        raise SystemExit(f"no prediction files matching {args.benchmark!r} in predictions/")

    for f in files:
        d = json.load(open(f))
        refs, hyps, durs = d["refs"], d["hyps"], d.get("durs")
        if durs and not args.keep_long:
            keep = [i for i, x in enumerate(durs) if x <= 30.0]
            refs = [refs[i] for i in keep]
            hyps = [hyps[i] for i in keep]
        wer = N.corpus_wer(refs, hyps, nf)
        print(f"{os.path.basename(f)[:-5]:16} n={len(refs):5}  WER={wer}")


if __name__ == "__main__":
    main()
