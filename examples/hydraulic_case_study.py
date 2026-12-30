"""SPC versus ML on the UCI hydraulic test rig.

On your machine (downloads about 73 MB the first time, into ~/.cache/qualml):
    python examples/hydraulic_case_study.py --download

With files you already unzipped:
    python examples/hydraulic_case_study.py --data path/to/folder

Smoke test on synthetic stand-in data (not results):
    python examples/hydraulic_case_study.py --standin

Writes hydraulic_results.md plus CSVs to --out (default: examples/output/hydraulic).
"""

import argparse
from pathlib import Path

from qualml.casestudies import run_hydraulic_case_study
from qualml.datasets import load_hydraulic, make_hydraulic_standin


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data", help="folder with the unzipped UCI .txt files")
    src.add_argument("--standin", action="store_true", help="synthetic stand-in, smoke test only")
    ap.add_argument("--download", action="store_true", help="download the UCI zip if missing")
    ap.add_argument("--alpha", type=float, default=0.01, help="per-cycle false-alarm budget")
    ap.add_argument(
        "--design",
        default="auto",
        choices=["auto", "all_optimal", "per_component"],
        help="how Phase I is chosen (auto picks per_component on the real rig)",
    )
    ap.add_argument("--out", default=str(Path(__file__).parent / "output" / "hydraulic"))
    args = ap.parse_args()

    if args.standin:
        features, conditions = make_hydraulic_standin()
        label = "SYNTHETIC STAND-IN (not the real rig; smoke test only)"
    else:
        features, conditions = load_hydraulic(
            args.data, download=args.download, stats=("mean", "std")
        )
        label = "UCI hydraulic test rig (Helwig et al., 2015, CC BY 4.0)"

    res = run_hydraulic_case_study(
        features, conditions, alpha=args.alpha, design=args.design, split=args.split, seed=args.seed
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = f"Data: {label}\n\n" + res.to_markdown()
    (out / "hydraulic_results.md").write_text(md, encoding="utf-8")
    res.rates.to_csv(out / "alarm_rates.csv")
    res.explanations.to_csv(out / "explanations.csv", index=False)
    res.counts.to_csv(out / "set_counts.csv", index=False)
    print(md)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
