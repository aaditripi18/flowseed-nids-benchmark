"""Judge gate P3-G0c (attack families) exactly as written in pilot/GATES.md Amendment A6 from the returned g0_results.csv files.
Usage: python g0_judge.py results_dir   (searches results_dir recursively for g0c_results.csv and g0c_NOT_SCORABLE.txt)"""
import sys
from pathlib import Path
import pandas as pd

ARMS = ["TGT100", "SSL100", "TABPFN100", "TABICL100"]
DATASETS = ["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-BoT-IoT-v3", "NF-CSE-CIC-IDS2018-v3"]


def main():
    root = Path(sys.argv[1])
    df = pd.concat([pd.read_csv(f) for f in root.rglob("g0c_results.csv")], ignore_index=True)
    df = df.drop_duplicates(["dataset", "seed", "method", "model"], keep="last")
    unscorable = {p.read_text().split(":")[0].strip() for p in root.rglob("g0c_NOT_SCORABLE.txt")}
    passes = 0
    for ds in DATASETS:
        d = df[df.dataset == ds]
        seeds = sorted(d.seed.unique())
        if ds in unscorable:
            print(f"{ds}: NOT SCORABLE (fewer than 3 scored families) -> counts as not passing (A5/A6)"); continue
        if d.empty:
            print(f"{ds}: no results yet"); continue
        best = d.groupby(["method", "model"]).f1.mean().groupby("method").max() * 100
        miss = [a for a in ["ORACLE"] + ARMS if a not in best]
        if miss or len(seeds) < 5:
            print(f"{ds}: incomplete (seeds {seeds}, missing arms {miss})"); continue
        gap = best["ORACLE"] - best[ARMS].max()
        ok = gap >= 8
        passes += ok
        print(f"{ds}: ORACLE {best['ORACLE']:.2f}, best arm {best[ARMS].idxmax()} {best[ARMS].max():.2f}, "
              f"gap {gap:.2f} -> {'>= 8' if ok else '< 8'}")
        print("   per arm:", {k: round(v, 2) for k, v in best.items()})
    print(f"P3-G0c: {passes} of 4 datasets with gap >= 8 -> {'PASSED' if passes >= 2 else 'NOT PASSED (yet or final)'}")


if __name__ == "__main__":
    main()
