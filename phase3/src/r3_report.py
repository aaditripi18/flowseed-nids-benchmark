"""Benchmark report (pilot/GATES.md Amendment A8 item 7): Round 2 rows + Round 3 rows.
Usage: python r3_report.py [results_r3_dir] [results_r2_dir]
Per cell (dataset, budget): seed mean +- sd of the best backbone per arm, one-sided Wilcoxon of the best arm against each
other arm with Holm correction, average rank over cells, Friedman test; RQ2 propagation effect; RQ5 iid vs A6 split."""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

HERE = Path(__file__).resolve().parent.parent
R3 = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_r3"
R2 = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results_r2"
SHORT = {"NF-UNSW-NB15-v3": "UNSW", "NF-ToN-IoT-v3": "ToN", "NF-BoT-IoT-v3": "BoT", "NF-CSE-CIC-IDS2018-v3": "CIC18"}


def load():
    fr = []
    for f in glob.glob(str(HERE / "results_r3pc" / "**" / "r3pc_results.csv"), recursive=True):  # A9 rows win
        d = pd.read_csv(f); d["round"] = 9; fr.append(d)
    for f in glob.glob(str(R2 / "**" / "r2_results.csv"), recursive=True):
        d = pd.read_csv(f); d["split"] = "a6"; d["round"] = 2; fr.append(d)
    for f in glob.glob(str(R3 / "**" / "r3_results.csv"), recursive=True):
        d = pd.read_csv(f); d["round"] = 3; fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    # A9 item 1: ProbCover rows whose delta came from K=Bmax != B are not used
    pc = d.method.isin(["PROBCOVER", "PROBCOVER-PLAIN"]) & (d["round"] != 9) & ~d.note.fillna("").str.contains("(K=B)", regex=False)
    ok = ((d["round"] == 2) & (d.budget == 100)) | ((d["round"] == 3) & ((d.budget == 500) | ((d.budget == 100) & (d.seed >= 5))))
    d = d[~(pc & ~ok)]
    d = d.drop_duplicates(["dataset", "split", "seed", "budget", "method", "model"], keep="first")
    d["ds"] = d.dataset.map(SHORT)
    return d


def best_backbone(d):
    """per (ds, split, budget, method): the backbone with the best seed mean; return per-seed f1 of that backbone"""
    g = d.groupby(["ds", "split", "budget", "method", "model"]).f1.mean().reset_index()
    g = g.loc[g.groupby(["ds", "split", "budget", "method"]).f1.idxmax()]
    k = d.merge(g[["ds", "split", "budget", "method", "model"]])
    return k.pivot_table(index=["ds", "split", "budget", "seed"], columns="method", values="f1") * 100


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def main():
    d = load()
    t = d[(d.split == "a6") & (d.method != "ORACLE")]
    thm = d[d.thm1_ok.notna() & (d.thm1_ok != "")]
    print(f"P3-G1 (all rows): {len(thm)} rows; Theorem 1 violations {int((thm.thm1_ok.astype(str) == 'False').sum())}; "
          f"Theorem 3 violations {int((thm.thm3_ok.astype(str) == 'False').sum())}")
    orc = d[(d.method == "ORACLE")].groupby(["ds", "split", "model"]).f1.mean().groupby(level=[0, 1]).max() * 100
    W = best_backbone(t)
    ranks = []
    for (ds, sp, B), w in W.groupby(level=[0, 1, 2]):
        w = w.droplevel([0, 1, 2])
        full = w.dropna(axis=1, how="all")
        mu = full.mean().sort_values(ascending=False)
        best = mu.index[0]
        print(f"\n== {ds}  B={B}  (ORACLE {orc.get((ds, sp), float('nan')):.2f})")
        others = [m for m in mu.index[1:]]
        ps = []
        for m in others:
            pr = full[[best, m]].dropna()
            diff = pr[best] - pr[m]
            ps.append(wilcoxon(diff, alternative="greater").pvalue if len(pr) >= 5 and (diff != 0).any() else 1.0)
        adj = dict(zip(others, holm(np.array(ps)) if ps else []))
        for m in mu.index:
            s = full[m].dropna()
            tag = "best" if m == best else f"Holm p={adj[m]:.3g}" + (" (tie)" if adj[m] >= 0.05 else "")
            print(f"   {m:17s} {s.mean():6.2f} +- {s.std():5.2f}  n={len(s):2d}  {tag}")
        common = full.dropna(axis=1)  # arms with all seeds of this cell
        if B in (50, 100):
            ranks.append(common.mean().rank(ascending=False).rename((ds, B)))
    if ranks:
        R = pd.concat(ranks, axis=1).dropna()
        print("\nAverage rank over the B=50/100 cells (lower is better), arms present in every cell:")
        print(R.mean(axis=1).sort_values().round(2).to_string())
        if R.shape[0] >= 3 and R.shape[1] >= 2:
            print("Friedman p =", f"{friedmanchisquare(*[R.loc[m].values for m in R.index]).pvalue:.3g}")

    print("\nRQ2 propagation effect (full pipeline minus -PLAIN, same rule, seed mean, best backbone each):")
    for (ds, sp, B), w in W.groupby(level=[0, 1, 2]):
        w = w.droplevel([0, 1, 2])
        parts = []
        for m in [c for c in w.columns if c.endswith("-PLAIN")]:
            r = m[:-6]
            if r in w.columns:
                pr = w[[r, m]].dropna()
                if len(pr):
                    parts.append(f"{r} {pr[r].mean() - pr[m].mean():+.2f}")
        if parts:
            print(f"   {ds} B={B}: " + ", ".join(parts))

    iid = d[d.split == "iid"]
    if len(iid):
        print("\nRQ5 random split vs A6 split (seed mean, best backbone; seeds in the iid check only):")
        Wi = best_backbone(d[d.split.isin(["iid", "a6"])])
        seeds = sorted(iid.seed.unique())
        for ds in sorted(iid.ds.unique()):
            print(f"   {ds}: ORACLE iid {orc.get((ds, 'iid'), float('nan')):.2f} vs a6 {orc.get((ds, 'a6'), float('nan')):.2f}")
            for B in (50, 100):
                for m in ("TGT", "RANDOM-PLAIN", "TYPICLUST", "FLOWSEED"):
                    try:
                        a_ = Wi.loc[(ds, "iid", B)][m].loc[seeds].mean(); b_ = Wi.loc[(ds, "a6", B)][m].loc[seeds].mean()
                        print(f"      B={B} {m:13s} iid {a_:6.2f}  a6 {b_:6.2f}  diff {a_ - b_:+.2f}")
                    except KeyError:
                        pass


if __name__ == "__main__":
    main()
