"""Every number, table and figure of the manuscript, computed from the raw result CSVs (19 Round 2/3 notebooks plus the
A9 ProbCover re-runs). Nothing is typed by hand. Usage (from this folder):
    python analysis.py
Outputs: numbers.json, tables/*.tex + tables/*.csv, figures/*.pdf + figures/*.png (300 dpi)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, studentized_range

HERE = Path(__file__).resolve().parent
P3 = HERE.parent / "phase3"
sys.path.insert(0, str(P3 / "src"))
import r3_report as R  # the same loader the study used (A9 rows win, stale ProbCover rows dropped)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False})
(HERE / "tables").mkdir(exist_ok=True); (HERE / "figures").mkdir(exist_ok=True)
DS = ["UNSW", "ToN", "BoT", "CIC18"]
BUD = [20, 50, 100, 200, 500]
RULES = ["FLOWSEED", "RANDOM", "MARGIN", "KCENTER", "TYPICLUST", "PROBCOVER", "MAXHERDING"]
LEARN = ["TGT", "SSL", "LS", "TABPFN", "TABICL"]
ARMS = RULES + [r + "-PLAIN" for r in RULES] + LEARN
NAME = {"FLOWSEED": "FLOWSEED", "RANDOM": "Random", "MARGIN": "Margin", "KCENTER": "$k$-Center", "TYPICLUST": "TypiClust",
        "PROBCOVER": "ProbCover", "MAXHERDING": "MaxHerding", "TGT": "Supervised", "SSL": "Self-training",
        "LS": "Label spreading", "TABPFN": "TabPFN v2", "TABICL": "TabICL v2", "ORACLE": "Oracle"}
for r in RULES:
    NAME[r + "-PLAIN"] = NAME[r] + "-plain"
PLAINNAME = {k: v.replace("$k$", "k") for k, v in NAME.items()}
N = {}  # numbers.json


def tex(s):
    return s.replace("_", r"\_").replace("%", r"\%")


d = R.load()
a6 = d[d.split == "a6"]
N["rows_total"] = int(len(d))
thm = d[d.thm1_ok.notna()]
N["thm_rows"] = int(len(thm))
N["thm1_viol"] = int((thm.thm1_ok.astype(str) == "False").sum())
N["thm3_viol"] = int((thm.thm3_ok.astype(str) == "False").sum())


def per_seed(frame, metric):
    """per (ds, split, budget, seed) x method: metric of the backbone with the best seed-mean macro-F1 (chosen on F1)"""
    g = frame.groupby(["ds", "split", "budget", "method", "model"]).f1.mean().reset_index()
    g = g.loc[g.groupby(["ds", "split", "budget", "method"]).f1.idxmax()]
    k = frame.merge(g[["ds", "split", "budget", "method", "model"]])
    return k.pivot_table(index=["ds", "split", "budget", "seed"], columns="method", values=metric) * 100


F1 = per_seed(a6[a6.method != "ORACLE"], "f1")
MCC = per_seed(a6[a6.method != "ORACLE"], "mcc")
BB = a6[a6.method != "ORACLE"].groupby(["ds", "budget", "method", "model"]).f1.mean().reset_index()
BB = BB.loc[BB.groupby(["ds", "budget", "method"]).f1.idxmax()]
N["backbone_hgb_share"] = round(float((BB.model == "hgb").mean()), 3)

orc = a6[a6.method == "ORACLE"].groupby(["ds", "model"]).agg(f1=("f1", "mean"), mcc=("mcc", "mean"), sd=("f1", "std"))
orc_best = orc.loc[orc.groupby(level=0).f1.idxmax()].droplevel(1) * 100
N["oracle"] = {k: {"f1": round(v.f1, 2), "mcc": round(v.mcc, 2), "sd": round(v.sd, 2)} for k, v in orc_best.iterrows()}


def holm(ps):
    return R.holm(np.asarray(ps, float))


def cell_stats(W, ds, B):
    w = W.loc[(ds, "a6", B)].dropna(axis=1, how="all")
    mu = w.mean().sort_values(ascending=False)
    best = mu.index[0]
    ps = []
    for m in mu.index[1:]:
        pr = w[[best, m]].dropna(); diff = pr[best] - pr[m]
        ps.append(wilcoxon(diff, alternative="greater").pvalue if len(pr) >= 5 and (diff != 0).any() else 1.0)
    adj = dict(zip(mu.index[1:], holm(ps)))
    adj[best] = np.nan
    return w, mu, best, adj


def boot_ci(x, B=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


# ---------------- Table: datasets ----------------
cnt = (P3 / "a6_count.txt").read_text(encoding="utf-8")
src_rows = []
for blk in cnt.split("\n== ")[0:]:
    blk = blk.lstrip("= ")
    if not blk.strip() or blk.startswith("SUMMARY"):
        continue
    head = blk.split("\n")[0]
    name = head.split(":")[0].strip()
    n = int(head.split("n=")[1].split()[0].replace(",", ""))
    sc = int(head.split("scored")[1].split()[0])
    ov = float(head.split("pool flow:")[1].strip().rstrip("%"))
    src_rows.append(dict(source=name, flows=n, scored=sc, overlap=ov))
src = pd.DataFrame(src_rows).drop_duplicates("source")
src = src[~src.source.str.startswith("SUMMARY")]
N["sources_flows_total"] = int(src.flows.sum()); N["n_sources"] = int(len(src))
nf = src[src.source.str.startswith("NF-")]
N["netflow_flows_total"] = int(nf.flows.sum())
POOL = {"UNSW": (1419249, 709632), "ToN": (16512152, 8256084), "BoT": (10160284, 5080144), "CIC18": (12069313, 6034662)}
# pool/test counts above are read from the notebooks' own log line "data a6 {...}" (flowseed-r3-*-c), checked equal to
# the sum of the per-family counts in a6_count.txt by the assertion below
fam_tab = {}
for blk in cnt.split("\n== "):
    blk = blk.lstrip("= ")
    head = blk.split("\n")[0]
    nm = head.split(":")[0].strip()
    fams = []
    for ln in blk.split("\n")[1:]:
        p = ln.split()
        if len(p) >= 7 and p[1] == "n" and p[3] == "pool":
            fams.append(dict(family=p[0], n=int(p[2].replace(",", "")), pool=int(p[4].replace(",", "")),
                             test=int(p[6].replace(",", "")), scored=ln.strip().endswith("SCORED")))
    if fams:
        fam_tab[nm] = pd.DataFrame(fams)
SHORT = {v: k for k, v in {"UNSW": "NF-UNSW-NB15-v3", "ToN": "NF-ToN-IoT-v3", "BoT": "NF-BoT-IoT-v3", "CIC18": "NF-CSE-CIC-IDS2018-v3"}.items()}
for nm, ft in fam_tab.items():
    if nm in SHORT:
        s = SHORT[nm]
        assert ft.pool.sum() == POOL[s][0] and ft.test.sum() == POOL[s][1], (s, ft.pool.sum(), POOL[s])
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Source & Flows & Families scored & Pool flows & Test flows & Cross-family overlap (\%) \\", r"\midrule"]
for _, r in src.iterrows():
    s = SHORT.get(r.source)
    pool, test = (f"{POOL[s][0]:,}", f"{POOL[s][1]:,}") if s else ("--", "--")
    lines.append(f"{tex(r.source)} & {r.flows:,} & {r.scored} & {pool} & {test} & {r.overlap:.1f} \\\\")
lines += [r"\midrule", f"Total & {src.flows.sum():,} & & & & \\\\", r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "datasets.tex").write_text("\n".join(lines), encoding="utf-8")
src.to_csv(HERE / "tables" / "datasets.csv", index=False)
N["pool_test"] = POOL
N["families"] = {s: int(len(fam_tab[nm])) for nm, s in SHORT.items()}
# minority families in the test windows
N["smallest_test_family"] = {s: (fam_tab[nm].sort_values("test").iloc[0].family, int(fam_tab[nm].test.min())) for nm, s in SHORT.items()}
N["benign_share"] = {s: round(float(fam_tab[nm].set_index("family").n.filter(regex="(?i)^benign$").sum() / fam_tab[nm].n.sum() * 100), 2) for nm, s in SHORT.items()}

# ---------------- Main tables (F1 / MCC at B=50,100) ----------------
def main_table(W, metric_name, fname, budgets=(50, 100), mark_ties=True):
    cols = [(ds, B) for ds in DS for B in budgets]
    info = {c: cell_stats(W, *c) for c in cols}
    hdr = " & ".join([f"\\multicolumn{{{len(budgets)}}}{{c}}{{{ds}}}" for ds in DS])
    sub = " & ".join([f"$B{{=}}{B}$" for _ in DS for B in budgets])
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule", f" & {hdr} \\\\",
             " ".join([f"\\cmidrule(lr){{{2 + i * len(budgets)}-{1 + (i + 1) * len(budgets)}}}" for i in range(len(DS))]),
             f"Method & {sub} \\\\", r"\midrule"]
    rows = []
    for grp, arms in (("Selection + propagation", RULES), ("Selection, backbone only (-plain)", [r + "-PLAIN" for r in RULES]),
                      ("Learners on uniformly random labels", LEARN)):
        lines.append(f"\\multicolumn{{{1 + len(cols)}}}{{l}}{{\\emph{{{grp}}}}} \\\\")
        for a in arms:
            cells = []
            for c in cols:
                w, mu, best, adj = info[c]
                if a not in w.columns:
                    cells.append("--"); continue
                m, s = w[a].mean(), w[a].std()
                txt = f"{m:.1f}\\,$\\pm$\\,{s:.1f}"
                if a == best:
                    txt = f"\\textbf{{{txt}}}"
                elif mark_ties and adj[a] >= 0.05:
                    txt = f"\\underline{{{txt}}}"
                cells.append(txt)
                rows.append(dict(ds=c[0], budget=c[1], method=a, mean=round(m, 3), sd=round(s, 3), n=int(w[a].notna().sum()),
                                 holm_p=None if a == best else round(float(adj[a]), 4), best=a == best))
            lines.append(f"{NAME[a]} & " + " & ".join(cells) + " \\\\")
    lines.append(r"\midrule")
    if metric_name == "F1":
        lines.append("Oracle (all pool labels) & " + " & ".join([f"{orc_best.loc[ds].f1:.1f}" for ds in DS for _ in budgets]) + " \\\\")
    else:
        lines.append("Oracle (all pool labels) & " + " & ".join([f"{orc_best.loc[ds].mcc:.1f}" for ds in DS for _ in budgets]) + " \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tables" / f"{fname}.tex").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows).to_csv(HERE / "tables" / f"{fname}.csv", index=False)
    return info


info50 = main_table(F1, "F1", "main_f1")
main_table(MCC, "MCC", "main_mcc")
main_table(F1, "F1", "curve_f1", budgets=(20, 200, 500), mark_ties=False)

# per-cell best arm and FLOWSEED position, all 20 cells
cells = []
for ds in DS:
    for B in BUD:
        w, mu, best, adj = cell_stats(F1, ds, B)
        n_sig = int(sum(1 for m in mu.index[1:] if adj[m] < 0.05))
        fl = "best" if best == "FLOWSEED" else ("behind" if adj["FLOWSEED"] < 0.05 else "not separable")
        ci = boot_ci(w[best])
        cells.append(dict(ds=ds, budget=B, best=best, best_mean=round(mu.iloc[0], 2), best_ci=[round(ci[0], 2), round(ci[1], 2)],
                          flowseed=round(float(w["FLOWSEED"].mean()), 2), flowseed_pos=fl, n_seeds=int(w[best].notna().sum()),
                          n_sig_behind=n_sig, n_arms=int(len(mu)), oracle=round(float(orc_best.loc[ds].f1), 2)))
C = pd.DataFrame(cells); C.to_csv(HERE / "tables" / "cells.csv", index=False)
N["cells"] = cells
N["flowseed_best_cells"] = int((C.flowseed_pos == "best").sum())
N["flowseed_behind_cells"] = int((C.flowseed_pos == "behind").sum())
N["best_counts"] = C.best.value_counts().to_dict()
# minimum attainable one-sided Wilcoxon p for n seeds
N["min_wilcoxon_p"] = {n: float(wilcoxon(np.arange(1, n + 1), alternative="greater").pvalue) for n in (5, 10)}

# ---------------- Ranks, Friedman, Nemenyi CD ----------------
ranks = []
for ds in DS:
    for B in (50, 100):
        w = F1.loc[(ds, "a6", B)].dropna(axis=1, how="all").dropna(axis=1)
        ranks.append(w.mean().rank(ascending=False).rename((ds, B)))
RK = pd.concat(ranks, axis=1).dropna()
avg = RK.mean(axis=1).sort_values()
fr = friedmanchisquare(*[RK.loc[m].values for m in RK.index])
k, nb = RK.shape
q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
cd = q * np.sqrt(k * (k + 1) / (6 * nb))
N["rank"] = {m: round(v, 2) for m, v in avg.items()}
N["friedman"] = {"stat": round(float(fr.statistic), 2), "p": float(f"{fr.pvalue:.3g}"), "k": int(k), "blocks": int(nb)}
N["nemenyi_cd"] = round(float(cd), 2)
# ranks for MCC too (robustness)
rk2 = []
for ds in DS:
    for B in (50, 100):
        w = MCC.loc[(ds, "a6", B)].dropna(axis=1, how="all").dropna(axis=1)
        rk2.append(w.mean().rank(ascending=False).rename((ds, B)))
RK2 = pd.concat(rk2, axis=1).dropna()
N["rank_mcc"] = {m: round(v, 2) for m, v in RK2.mean(axis=1).sort_values().items()}
N["friedman_mcc_p"] = float(f"{friedmanchisquare(*[RK2.loc[m].values for m in RK2.index]).pvalue:.3g}")
# ranks over all 20 cells for the arms present everywhere (5 seeds at curve budgets)
rk3 = []
for ds in DS:
    for B in BUD:
        w = F1.loc[(ds, "a6", B)].dropna(axis=1, how="all").dropna(axis=1)
        rk3.append(w.mean().rank(ascending=False).rename((ds, B)))
RK3 = pd.concat(rk3, axis=1).dropna()
N["rank_all20"] = {m: round(v, 2) for m, v in RK3.mean(axis=1).sort_values().items()}
N["friedman_all20_p"] = float(f"{friedmanchisquare(*[RK3.loc[m].values for m in RK3.index]).pvalue:.3g}")
rk = pd.DataFrame({"rank_f1_B50_100": avg, "rank_mcc_B50_100": RK2.mean(axis=1), "rank_f1_all20": RK3.mean(axis=1)}).round(2)
rk.to_csv(HERE / "tables" / "ranks.csv")
lines = [r"\begin{tabular}{lrrr}", r"\toprule",
         r"Method & Macro-F1, 8 cells & MCC, 8 cells & Macro-F1, 20 cells \\", r"\midrule"]
for m, r in rk.sort_values("rank_f1_B50_100").iterrows():
    lines.append(f"{NAME[m]} & {r.rank_f1_B50_100:.2f} & {r.rank_mcc_B50_100:.2f} & {r.rank_f1_all20:.2f} \\\\")
lines += [r"\midrule", f"Friedman $p$ & {N['friedman']['p']:.2g} & {N['friedman_mcc_p']:.2g} & {N['friedman_all20_p']:.2g} \\\\",
          r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "ranks.tex").write_text("\n".join(lines), encoding="utf-8")

# CD diagram
fig, ax = plt.subplots(figsize=(7.0, 2.9))
lo, hi = 1, k
ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1); ax.axis("off")
ax.hlines(0.85, lo, hi, color="k", lw=0.8)
for t in range(lo, hi + 1):
    ax.vlines(t, 0.85, 0.88, color="k", lw=0.8); ax.text(t, 0.90, str(t), ha="center", fontsize=7)
ax.hlines(0.97, lo, lo + cd, color="k", lw=1.2); ax.text(lo + cd / 2, 0.985, f"CD = {cd:.2f}", ha="center", fontsize=7)
items = list(avg.items()); half = (len(items) + 1) // 2
for i, (m, v) in enumerate(items):
    left = i < half
    y = 0.78 - (i if left else len(items) - 1 - i) * 0.08
    xt = lo - 0.4 if left else hi + 0.4
    ax.plot([v, v], [0.85, y], color="k", lw=0.6); ax.plot([v, xt], [y, y], color="k", lw=0.6)
    ax.text(xt + (-0.05 if left else 0.05), y, f"{PLAINNAME[m]} ({v:.2f})", ha="right" if left else "left", va="center", fontsize=6.5)
# cliques: maximal groups within CD
vals = avg.values; groups = []
for i in range(len(vals)):
    j = i
    while j + 1 < len(vals) and vals[j + 1] - vals[i] <= cd:
        j += 1
    if j > i and not any(g[0] <= i and j <= g[1] for g in groups):
        groups.append((i, j))
for gi, (i, j) in enumerate(groups):
    yy = 0.82 - gi * 0.025
    ax.hlines(yy, vals[i] - 0.05, vals[j] + 0.05, color="0.3", lw=2)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"cd_diagram.{e}", bbox_inches="tight")
plt.close(fig)
N["cd_groups"] = [[items[i][0], items[j][0]] for i, j in groups]

# ---------------- Budget curves ----------------
show = ["FLOWSEED", "TYPICLUST", "PROBCOVER", "MAXHERDING", "RANDOM", "RANDOM-PLAIN", "TABICL", "TABPFN"]
sty = {"FLOWSEED": ("#0072B2", "o", "-"), "TYPICLUST": ("#D55E00", "s", "-"), "PROBCOVER": ("#009E73", "^", "-"),
       "MAXHERDING": ("#CC79A7", "v", "-"), "RANDOM": ("#555555", "D", "-"), "RANDOM-PLAIN": ("#555555", "D", ":"),
       "TABICL": ("#E69F00", "P", "--"), "TABPFN": ("#56B4E9", "X", "--")}
fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.3), sharex=True)
curve = []
for ax, ds in zip(axs, DS):
    for m in show:
        ys, lo_, hi_ = [], [], []
        for B in BUD:
            w = F1.loc[(ds, "a6", B)]
            x = w[m].dropna() if m in w else pd.Series(dtype=float)
            ys.append(x.mean()); ci = boot_ci(x); lo_.append(ci[0]); hi_.append(ci[1])
            curve.append(dict(ds=ds, budget=B, method=m, mean=round(x.mean(), 3), lo=round(ci[0], 3), hi=round(ci[1], 3), n=len(x)))
        c, mk, ls = sty[m]
        ax.plot(BUD, ys, color=c, marker=mk, ls=ls, lw=1, ms=3, label=PLAINNAME[m])
        ax.fill_between(BUD, lo_, hi_, color=c, alpha=0.08, lw=0)
    ax.axhline(orc_best.loc[ds].f1, color="k", lw=0.6, ls="-.")
    ax.set_xscale("log"); ax.set_xticks(BUD); ax.set_xticklabels([str(b) for b in BUD]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title(f"{ds} (oracle {orc_best.loc[ds].f1:.1f})"); ax.set_xlabel("Labels $B$")
axs[0].set_ylabel("Macro-F1 (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"budget_curves.{e}", bbox_inches="tight")
plt.close(fig)
pd.DataFrame(curve).to_csv(HERE / "tables" / "budget_curves.csv", index=False)
# share of oracle reached at B=500 by best arm
N["best_at_500_share_of_oracle"] = {ds: round(float(C[(C.ds == ds) & (C.budget == 500)].best_mean.iloc[0] / orc_best.loc[ds].f1 * 100), 1) for ds in DS}
N["gain_20_to_500_best"] = {ds: round(float(C[(C.ds == ds) & (C.budget == 500)].best_mean.iloc[0] - C[(C.ds == ds) & (C.budget == 20)].best_mean.iloc[0]), 2) for ds in DS}

# ---------------- RQ2 propagation effect ----------------
prop = []
for ds in DS:
    for B in BUD:
        w = F1.loc[(ds, "a6", B)]
        for r in RULES:
            if r in w and r + "-PLAIN" in w:
                pr = w[[r, r + "-PLAIN"]].dropna()
                if len(pr):
                    diff = pr[r] - pr[r + "-PLAIN"]
                    p2 = wilcoxon(diff).pvalue if len(pr) >= 5 and (diff != 0).any() else np.nan
                    prop.append(dict(ds=ds, budget=B, rule=r, delta=round(diff.mean(), 3), n=len(pr), p_two_sided=p2))
P = pd.DataFrame(prop)
# A8 item 6: -PLAIN and full arms of the same seed come from different encoder trainings in Round 2 vs Round 3 at B=50/100,
# so the paired test is reported only as descriptive; the main statement uses the seed-mean difference
P.to_csv(HERE / "tables" / "propagation.csv", index=False)
piv = P.pivot_table(index=["ds", "budget"], columns="rule", values="delta")
lines = [r"\begin{tabular}{ll" + "r" * len(RULES) + "}", r"\toprule",
         "Dataset & $B$ & " + " & ".join(NAME[r] for r in RULES) + r" \\", r"\midrule"]
for (ds, B), r in piv.iterrows():
    lines.append(f"{ds if B == 20 else ''} & {B} & " + " & ".join(f"{r[c]:+.1f}" if not np.isnan(r[c]) else "--" for c in RULES) + r" \\")
    if B == 500 and ds != DS[-1]:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "propagation.tex").write_text("\n".join(lines), encoding="utf-8")
N["prop_positive_share"] = round(float((P.delta > 0).mean()), 3)
N["prop_by_budget_mean"] = {int(B): round(float(v), 2) for B, v in P.groupby("budget").delta.mean().items()}
N["prop_by_ds_mean"] = {ds: round(float(v), 2) for ds, v in P.groupby("ds").delta.mean().items()}
N["prop_n"] = int(len(P))
fig, ax = plt.subplots(figsize=(3.5, 2.3))
for ds, c in zip(DS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]):
    s = P[P.ds == ds].groupby("budget").delta.mean()
    ax.plot(s.index, s.values, marker="o", ms=3, lw=1, color=c, label=ds)
ax.axhline(0, color="k", lw=0.6); ax.set_xscale("log"); ax.set_xticks(BUD); ax.set_xticklabels([str(b) for b in BUD]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("Labels $B$"); ax.set_ylabel("Propagation effect (F1 points)\nmean over 7 rules"); ax.legend(frameon=False, ncol=2)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"propagation.{e}", bbox_inches="tight")
plt.close(fig)

# ---------------- RQ3 foundation models vs best selection ----------------
fm = []
for ds in DS:
    for B in BUD:
        w = F1.loc[(ds, "a6", B)]
        bestsel = max([r for r in RULES + [x + "-PLAIN" for x in RULES] if r in w], key=lambda r: w[r].mean())
        bestfm = max(["TABPFN", "TABICL"], key=lambda r: w[r].mean())
        fm.append(dict(ds=ds, budget=B, best_selection=bestsel, sel=round(w[bestsel].mean(), 2), best_fm=bestfm,
                       fm=round(w[bestfm].mean(), 2), tgt=round(w["TGT"].mean(), 2), typ=round(w["TYPICLUST"].mean(), 2)))
FM = pd.DataFrame(fm); FM.to_csv(HERE / "tables" / "foundation.csv", index=False)
N["fm_beats_best_selection_cells"] = int((FM.fm > FM.sel).sum())
N["fm_beats_tgt_cells"] = int((FM.fm > FM.tgt).sum())
N["fm_beats_typiclust_cells"] = int((FM.fm > FM.typ).sum())
N["fm_wins"] = FM[FM.fm > FM.sel][["ds", "budget", "best_fm", "fm", "sel"]].to_dict("records")

# ---------------- RQ5 iid vs per-family chronological ----------------
iid = d[d.split == "iid"]
Wi = per_seed(d[d.split.isin(["iid", "a6"]) & (d.method != "ORACLE")], "f1")
orc2 = d[d.method == "ORACLE"].groupby(["ds", "split", "model"]).f1.mean().groupby(level=[0, 1]).max() * 100
seeds = sorted(iid.seed.unique())
rq5 = []
for ds in DS:
    rq5.append(dict(ds=ds, budget=0, method="ORACLE", iid=round(orc2[(ds, "iid")], 2), a6=round(orc2[(ds, "a6")], 2)))
    for B in (50, 100):
        for m in ("TGT", "RANDOM-PLAIN", "TYPICLUST", "FLOWSEED"):
            a_ = Wi.loc[(ds, "iid", B)][m].loc[seeds].mean(); b_ = Wi.loc[(ds, "a6", B)][m].loc[seeds].mean()
            rq5.append(dict(ds=ds, budget=B, method=m, iid=round(a_, 2), a6=round(b_, 2)))
Q = pd.DataFrame(rq5); Q["diff"] = (Q.iid - Q.a6).round(2); Q.to_csv(HERE / "tables" / "split_check.csv", index=False)
N["iid_seeds"] = [int(s) for s in seeds]
N["oracle_inflation"] = {ds: round(float(Q[(Q.ds == ds) & (Q.method == "ORACLE")]["diff"].iloc[0]), 2) for ds in DS}
N["iid_diff_range"] = [float(Q[Q.budget > 0]["diff"].min()), float(Q[Q.budget > 0]["diff"].max())]
N["iid_diff_positive"] = int((Q[Q.budget > 0]["diff"] > 0).sum()); N["iid_diff_n"] = int((Q.budget > 0).sum())
# rank change of the 4 arms under the two splits
rc = {}
for ds in DS:
    for B in (50, 100):
        sub = Q[(Q.ds == ds) & (Q.budget == B)].set_index("method")
        rc[f"{ds}-{B}"] = {"iid": list(sub.iid.sort_values(ascending=False).index), "a6": list(sub.a6.sort_values(ascending=False).index)}
N["iid_order"] = rc
N["iid_top_changes"] = int(sum(v["iid"][0] != v["a6"][0] for v in rc.values()))
lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"Dataset & Arm ($B$) & Random split & Per-family chronological & Difference \\", r"\midrule"]
for ds in DS:
    for _, r in Q[Q.ds == ds].iterrows():
        lab = "Oracle" if r.method == "ORACLE" else f"{NAME[r.method]} ({r.budget})"
        lines.append(f"{ds if r.method == 'ORACLE' else ''} & {lab} & {r.iid:.1f} & {r.a6:.1f} & {r['diff']:+.1f} \\\\")
    if ds != DS[-1]:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "split_check.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------- Per-family recall (B=100, best backbone) ----------------
pick = ["ORACLE", "TYPICLUST", "FLOWSEED", "PROBCOVER", "TABICL", "TGT"]
fam_rows = []
for ds in DS:
    for m in pick:
        sub = a6[(a6.ds == ds) & (a6.method == m) & ((a6.budget == 100) | (m == "ORACLE"))]
        if not len(sub):
            continue
        mb = sub.groupby("model").f1.mean().idxmax()
        rec = pd.DataFrame([json.loads(x) for x in sub[sub.model == mb].fam_recall]).mean() * 100
        for f, v in rec.items():
            fam_rows.append(dict(ds=ds, method=m, family=f, recall=round(v, 2)))
# readable, distinct family labels for Fig. 4 (raw CIC18 names are long and share prefixes)
FAMLABEL = {"Brute_Force_-Web": "BruteForce-Web", "Brute_Force_-XSS": "BruteForce-XSS", "DDOS_attack-HOIC": "DDoS-HOIC",
            "DDOS_attack-LOIC-UDP": "DDoS-LOIC-UDP", "DDoS_attacks-LOIC-HTTP": "DDoS-LOIC-HTTP",
            "DoS_attacks-GoldenEye": "DoS-GoldenEye", "DoS_attacks-Hulk": "DoS-Hulk", "DoS_attacks-SlowHTTPTest": "DoS-SlowHTTP",
            "DoS_attacks-Slowloris": "DoS-Slowloris", "Infilteration": "Infiltration", "SQL_Injection": "SQL-Injection"}
FR = pd.DataFrame(fam_rows); FR.to_csv(HERE / "tables" / "family_recall.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(7.16, 3.3), gridspec_kw={"width_ratios": [10, 10, 5, 15]})
for ax, ds in zip(axs, DS):
    M = FR[FR.ds == ds].pivot(index="method", columns="family", values="recall").loc[[p for p in pick if p in FR[FR.ds == ds].method.unique()]]
    im = ax.imshow(M.values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(M))); ax.set_yticklabels([PLAINNAME[i] for i in M.index] if ds == DS[0] else [])
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([FAMLABEL.get(c, c) for c in M.columns], rotation=90, fontsize=5.5)
    ax.set_title(ds)
    for (i, j), v in np.ndenumerate(M.values):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.5, color="w" if v < 60 else "k")
fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01, label="Recall (%)")
for e in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"family_recall.{e}", bbox_inches="tight")
plt.close(fig)
# families never recalled above 10% by the best label-scarce arm at B=100
hard = {}
for ds in DS:
    t = FR[(FR.ds == ds) & (FR.method == "TYPICLUST")].set_index("family").recall
    o = FR[(FR.ds == ds) & (FR.method == "ORACLE")].set_index("family").recall
    hard[ds] = {"typiclust_below10": sorted(t[t < 10].index.tolist()), "oracle_below10": sorted(o[o < 10].index.tolist()),
                "n": int(len(t))}
N["hard_families"] = hard

# ---------------- FLOWSEED diagnostics (Theorems 1 and 3) ----------------
fs = a6[a6.method == "FLOWSEED"].copy()
diag = fs.groupby(["ds", "budget"]).agg(eps=("eps_S", "mean"), err=("err_S", "mean"), bound=("bound1_S", "mean"),
                                         cov_pool=("cov_pool", "mean"), cov_cert=("cov_cert", "mean"),
                                         test_cov=("test_covered", "mean"), test_prop=("test_propagated", "mean"),
                                         prop_acc=("test_prop_acc", "mean"), n=("seed", "count")).reset_index()
diag.to_csv(HERE / "tables" / "flowseed_diag.csv", index=False)
N["bound_nonvacuous_share"] = round(float((fs.bound1_S < 1).mean()), 3)
N["bound_slack_median"] = round(float((fs.bound1_S - fs.err_S).median()), 3)
N["eps_median"] = round(float(fs.eps_S.median()), 3)
N["eps_by_ds"] = {ds: round(float(v), 3) for ds, v in fs.groupby("ds").eps_S.median().items()}
N["cert_over_pool_median"] = round(float((fs.cov_cert / fs.cov_pool).median()), 3)
N["prop_acc_median"] = round(float(fs.test_prop_acc.median()), 3)
N["prop_acc_by_ds"] = {ds: round(float(v), 3) for ds, v in fs.groupby("ds").test_prop_acc.median().items()}
lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Dataset & $B$ & $\hat\varepsilon_c$ & $\widehat{\mathrm{err}}$ & Bound (Thm 1) & Cov. exact & Cov. certified & Test propagated & Propagation acc. \\",
         r"\midrule"]
for _, r in diag.iterrows():
    lines.append(f"{r.ds if r.budget == 20 else ''} & {int(r.budget)} & {r.eps:.2f} & {r.err:.2f} & {r.bound:.2f} & {r.cov_pool:.2f} & {r.cov_cert:.2f} & {r.test_prop:.2f} & {r.prop_acc:.2f} \\\\")
    if r.budget == 500 and r.ds != diag.ds.iloc[-1]:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "flowseed_diag.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------- Runtime and memory ----------------
# wall clock per notebook from the logs ("DONE total secs"), peak RSS / GPU from the rows
wc = []
for res, pfx in (("results_r2", "r2"), ("results_r3", "r3"), ("results_r3pc", "r3pc")):
    for lg in (P3 / res).rglob("*.log"):
        txt = lg.read_text(encoding="utf-8", errors="replace")
        i = txt.rfind("DONE total secs")
        if i < 0:
            continue
        secs = float(txt[i:].split("secs")[1].split("\\n")[0].strip())
        env = json.loads(next(lg.parent.glob("*env.json")).read_text())
        wc.append(dict(round=pfx, notebook=lg.parent.name, dataset=env["dataset"], hours=round(secs / 3600, 2), gpu=env.get("gpu")))
WC = pd.DataFrame(wc); WC.to_csv(HERE / "tables" / "wallclock.csv", index=False)
N["notebooks"] = int(len(WC)); N["gpu_hours_total"] = round(float(WC.hours.sum()), 1)
N["gpus"] = sorted(WC.gpu.dropna().unique().tolist())
N["notebooks_by_round"] = WC.groupby("round").size().to_dict()
# per-stage seconds (FLOWSEED rows carry stage_secs for the shared pipeline)
st = []
for _, r in a6[a6.stage_secs.notna()].iterrows():
    s = json.loads(r.stage_secs); s.update(ds=r.ds, seed=r.seed)
    st.append(s)
ST = pd.DataFrame(st).drop_duplicates(["ds", "seed"]).groupby("ds").median(numeric_only=True).drop(columns="seed")
ST.to_csv(HERE / "tables" / "stages.csv")
sel = a6[a6.method.isin(RULES)].groupby(["ds", "method", "budget"]).sel_secs.median().reset_index()
sel.to_csv(HERE / "tables" / "selection_secs.csv", index=False)
mem = d.groupby("ds").agg(rss=("peak_rss_gb", "max"), gpu=("gpu_peak_gb", "max"))
N["peak_rss"] = {k: float(v) for k, v in mem.rss.items()}; N["peak_gpu"] = {k: float(v) for k, v in mem.gpu.items()}
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & Pool flows & Rank-Gauss & Encoder & Encode & $k$-means & Assign & $\rho$ & Peak RAM / GPU (GB) \\", r"\midrule"]
for ds in DS:
    s = ST.loc[ds]
    lines.append(f"{ds} & {POOL[ds][0]:,} & {s.rankgauss:.0f} & {s.s1_train:.0f} & {s.s1_encode:.0f} & {s.s2_kmeans:.0f} & {s.s2_assign:.0f} & {s.s3_rho:.1f} & {mem.loc[ds].rss:.1f} / {mem.loc[ds].gpu:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "stages.tex").write_text("\n".join(lines), encoding="utf-8")
N["stage_secs"] = {ds: {k: round(float(v), 1) for k, v in ST.loc[ds].items()} for ds in DS}
selB = sel[sel.budget.isin([100, 500])].pivot_table(index=["method"], columns=["ds", "budget"], values="sel_secs")
selB.to_csv(HERE / "tables" / "selection_secs_wide.csv")
lines = [r"\begin{tabular}{l" + "r" * len(DS) * 2 + "}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{ds}}}" for ds in DS) + r" \\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DS))),
         "Rule & " + " & ".join("$B{=}100$ & $B{=}500$" for _ in DS) + r" \\", r"\midrule"]
for m in RULES:
    vals = []
    for ds in DS:
        for B in (100, 500):
            v = sel[(sel.ds == ds) & (sel.method == m) & (sel.budget == B)].sel_secs
            vals.append(f"{v.iloc[0]:.1f}" if len(v) else "--")
    lines.append(f"{NAME[m]} & " + " & ".join(vals) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "selection_secs.tex").write_text("\n".join(lines), encoding="utf-8")
N["sel_secs"] = {f"{r.ds}-{r.method}-{int(r.budget)}": float(r.sel_secs) for _, r in sel.iterrows()}

# ProbCover delta = 0 cases
pc = a6[a6.method == "PROBCOVER"].copy()
pc["delta"] = pc.note.str.extract(r"delta ([0-9.e+-]+)")[0].astype(float)
z = pc.drop_duplicates(["ds", "seed", "budget"])
N["probcover_delta0"] = z[z.delta == 0].groupby(["ds", "budget"]).seed.nunique().rename(lambda x: str(x)).to_dict() if False else \
    {f"{a}-{b}": int(c) for (a, b), c in z[z.delta == 0].groupby(["ds", "budget"]).seed.nunique().items()}
N["probcover_runs"] = int(len(z))

(HERE / "numbers.json").write_text(json.dumps(N, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: N[k] for k in ["rows_total", "thm_rows", "thm1_viol", "thm3_viol", "rank", "friedman", "nemenyi_cd",
                                     "flowseed_best_cells", "flowseed_behind_cells", "notebooks", "gpu_hours_total"]}, indent=1))
