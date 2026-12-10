"""Round 2 interim report (Amendment A7 item 1: P3-G2/P3-G3 are judged only after the deferred baselines are in).
Reads every r2_results.csv under the given folder and prints, per dataset and budget:
- seed-mean macro-F1 of each arm (best of its backbones, chosen on the seed mean), and seeds present;
- FLOWSEED vs the strongest other arm: share of (ORACLE - strongest) closed, one-sided Wilcoxon p (FLOWSEED > strongest);
- FLOWSEED vs the best coverage selection baseline (PROBCOVER, MAXHERDING, TYPICLUST) at the same budget;
- P3-G1: count of rows where Theorem 1 or Theorem 3 failed (any failure is a bug).
Usage: python r2_report.py <results_dir>"""
import csv, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

rows = [r for f in Path(sys.argv[1]).rglob("r2_results.csv") for r in csv.DictReader(open(f, newline=""))]
if not rows:
    sys.exit("no r2_results.csv found")
F = defaultdict(dict)  # (dataset, budget, method, model) -> {seed: f1}
for r in rows:
    F[(r["dataset"], int(r["budget"]), r["method"], r["model"])][int(r["seed"])] = 100 * float(r["f1"])
bad1 = [r for r in rows if r["thm1_ok"] == "False"]
bad3 = [r for r in rows if r["thm3_ok"] == "False"]
print(f"P3-G1: {len(rows)} rows; Theorem 1 violations {len(bad1)}; Theorem 3 violations {len(bad3)}")

for ds in sorted({k[0] for k in F}):
    orc = {}
    for (d, b, me, mo), v in F.items():
        if d == ds and me == "ORACLE":
            orc[mo] = v
    best_orc = max(orc.values(), key=lambda v: np.mean(list(v.values()))) if orc else {}
    for B in sorted({k[1] for k in F if k[0] == ds and k[1] > 0}):
        arms = defaultdict(dict)
        for (d, b, me, mo), v in F.items():
            if d == ds and b == B:
                arms[me][mo] = v
        best = {me: max(v.values(), key=lambda s: np.mean(list(s.values()))) for me, v in arms.items()}
        print(f"\n== {ds}  B={B}  (ORACLE {np.mean(list(best_orc.values())):.2f})")
        for me, s in sorted(best.items(), key=lambda kv: -np.mean(list(kv[1].values()))):
            print(f"   {me:<11} {np.mean(list(s.values())):6.2f} +- {np.std(list(s.values())):5.2f}  seeds {sorted(s)}")
        if "FLOWSEED" not in best:
            continue
        fs = best["FLOWSEED"]
        others = {me: s for me, s in best.items() if me != "FLOWSEED"}
        strong = max(others, key=lambda me: np.mean(list(others[me].values())))
        common = sorted(set(fs) & set(others[strong]))
        a = np.array([fs[s] for s in common]); b = np.array([others[strong][s] for s in common])
        o = np.mean(list(best_orc.values()))
        closed = (a.mean() - b.mean()) / (o - b.mean()) if o > b.mean() else float("nan")
        p = wilcoxon(a, b, alternative="greater").pvalue if len(common) >= 5 and np.any(a != b) else float("nan")
        print(f"   FLOWSEED vs strongest ({strong}): {a.mean() - b.mean():+.2f} on {len(common)} seeds, "
              f"closes {closed:.0%} of the gap, one-sided Wilcoxon p = {p:.4g}")
        cov = {me: s for me, s in best.items() if me in ("PROBCOVER", "MAXHERDING", "TYPICLUST")}
        if cov:
            cb = max(cov, key=lambda me: np.mean(list(cov[me].values())))
            print(f"   FLOWSEED vs best coverage baseline ({cb}): "
                  f"{np.mean(list(fs.values())) - np.mean(list(cov[cb].values())):+.2f}")
