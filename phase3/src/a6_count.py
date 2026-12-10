"""Amendment A6 item 6: CPU-only count of scored families under the per-family chronological split, on all 7 sources.
Trains nothing. Per family: sort by start time, first floor(0.6 n) -> pool, up to floor(0.7 n) -> gap, rest -> test.
Scored = >= 20 pool and >= 20 test flows; a source is scorable with >= 3 scored families.
Also reports cross-family overlap: share of test flows that start before the latest pool flow.
Usage: python -I a6_count.py <data_dir>   (expects netflow_v3/*.zip, cidds001/CIDDS-001.zip, litnet2020/ALLinONE.zip)"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1])


def nf_v3(name):
    z = zipfile.ZipFile(D / "netflow_v3" / f"{name}.zip")
    m = [n for n in z.namelist() if n.lower().endswith(".csv") and "features" not in n.lower().rsplit("/", 1)[-1]]
    assert len(m) == 1, m
    T, F = [], []
    for ch in pd.read_csv(z.open(m[0]), usecols=["FLOW_START_MILLISECONDS", "Attack"], chunksize=2_000_000):
        T.append(ch["FLOW_START_MILLISECONDS"].to_numpy(np.int64)); F.append(ch["Attack"].astype(str).to_numpy())
    return np.concatenate(T), np.concatenate(F)


def cidds(part):
    z = zipfile.ZipFile(D / "cidds001" / "CIDDS-001.zip")
    T, F = [], []
    for m in sorted(n for n in z.namelist() if f"/{part}/" in n and n.endswith(".csv")):
        for ch in pd.read_csv(z.open(m), usecols=["Date first seen", "class", "attackType"], dtype=str, chunksize=2_000_000):
            a = ch["attackType"].str.strip()
            T.append(pd.to_datetime(ch["Date first seen"].str.strip()).values.astype("datetime64[ms]").astype(np.int64))
            F.append(a.where(a != "---", ch["class"].str.strip()).to_numpy())
    return np.concatenate(T), np.concatenate(F)


def litnet():
    z = zipfile.ZipFile(D / "litnet2020" / "ALLinONE.zip")
    cols = ["ts_year", "ts_month", "ts_day", "ts_hour", "ts_min", "ts_second", "attack_t"]
    T, F = [], []
    for ch in pd.read_csv(z.open("allFlows.csv"), usecols=cols, dtype=str, chunksize=2_000_000):
        v = ch[cols[:6]].astype(np.int64).values
        T.append(((((v[:, 0] * 100 + v[:, 1]) * 100 + v[:, 2]) * 100 + v[:, 3]) * 100 + v[:, 4]) * 100 + v[:, 5])
        F.append(ch["attack_t"].str.strip().replace({"none": "normal"}).to_numpy())
    return np.concatenate(T), np.concatenate(F)


SOURCES = [("NF-UNSW-NB15-v3", lambda: nf_v3("NF-UNSW-NB15-v3")), ("NF-ToN-IoT-v3", lambda: nf_v3("NF-ToN-IoT-v3")),
           ("NF-BoT-IoT-v3", lambda: nf_v3("NF-BoT-IoT-v3")), ("NF-CSE-CIC-IDS2018-v3", lambda: nf_v3("NF-CSE-CIC-IDS2018-v3")),
           ("CIDDS-001 OpenStack", lambda: cidds("OpenStack")), ("CIDDS-001 ExternalServer", lambda: cidds("ExternalServer")),
           ("LITNET-2020", litnet)]
NOT_FAMILIES = {"suspicious", "unknown"}  # CIDDS external: unlabelled internet traffic, not attack families

summary = []
for name, fn in SOURCES:
    t, f = fn()
    pool_t, test_t, rows = [], [], []
    for fam in sorted(set(f.tolist())):
        tt = np.sort(t[f == fam], kind="stable"); n = len(tt)
        p, g = int(0.6 * n), int(0.7 * n)
        pool_t.append(tt[:p]); test_t.append(tt[g:])
        ok = p >= 20 and n - g >= 20
        rows.append((fam, n, p, n - g, ok))
    tp_max = np.concatenate(pool_t).max()
    te = np.concatenate(test_t)
    overlap = float((te < tp_max).mean())
    S = [r[0] for r in rows if r[4]]
    S_att = [s for s in S if s not in NOT_FAMILIES]
    verdict = "SCORABLE" if len(S_att) >= 3 else "NOT SCORABLE"
    print(f"\n== {name}: n={len(t):,}  scored {len(S_att)} -> {verdict};  test flows earlier than latest pool flow: {overlap:.1%}")
    for fam, n, p, q, ok in rows:
        print(f"   {fam:<28} n {n:>12,}  pool {p:>12,}  test {q:>11,}  {'SCORED' if ok and fam not in NOT_FAMILIES else ''}")
    summary.append((name, len(t), len(S_att), verdict, overlap))
    del t, f
print("\nSUMMARY")
for s in summary:
    print(f"  {s[0]:<26} n {s[1]:>12,}  scored families {s[2]:>3}  {s[3]:<13} cross-family overlap {s[4]:.1%}")
