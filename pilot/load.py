"""Build aligned, sampled CIC-IDS2017 / CSE-CIC-IDS2018 tables for the pilot (see GATES.md).
Writes pilot/cache/{d17,d18}.parquet. Raw data is read only, never modified."""
import os, sys, zipfile, re
import numpy as np, pandas as pd
from pathlib import Path

RAW = Path(os.environ.get("CIC_RAW", "data/raw"))  # folder holding cicids2017/MachineLearningCSV.zip and cseids2018/*.csv
OUT = Path(__file__).resolve().parent / "cache"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(12345)
BENIGN_P18 = 0.04      # keep share of 2018 benign rows while streaming
ATTACK_CAP = 400_000   # per family cap while streaming (sampling later)

def family(label: str):
    l = label.strip().lower()
    if l in ("benign",): return "benign"
    if "ddos" in l: return "ddos"
    if l.startswith("dos"): return "dos"
    if "ftp" in l: return "ftp_bf"
    if "ssh" in l: return "ssh_bf"
    if "web" in l or "xss" in l or "sql" in l: return "web"
    if l == "bot": return "bot"
    if "infilt" in l: return "infiltration"
    return None  # PortScan, Heartbleed, header rows -> dropped

def load17():
    frames = []
    with zipfile.ZipFile(RAW / "cicids2017/MachineLearningCSV.zip") as z:
        for n in z.namelist():
            if not n.endswith(".csv"): continue
            df = pd.read_csv(z.open(n), encoding="latin-1", low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in df.columns if c not in ("Label", "Fwd Header Length.1")]
    return df, cols

def load18():
    keep, cols18 = [], None
    for f in sorted((RAW / "cseids2018").glob("*.csv")):
        for ch in pd.read_csv(f, chunksize=500_000, low_memory=False, dtype=str):
            ch = ch[ch["Label"] != "Label"]
            fam = ch["Label"].map(family)
            ben = (fam == "benign") & (rng.random(len(ch)) < BENIGN_P18)
            att = fam.notna() & (fam != "benign")
            keep.append(ch[ben | att])
        print("read", f.name, flush=True)
    df = pd.concat(keep, ignore_index=True)
    drop = {"Label", "Protocol", "Timestamp", "Flow ID", "Src IP", "Src Port", "Dst IP"}
    cols18 = [c for c in df.columns if c not in drop]
    return df, cols18

def main():
    d17, c17 = load17(); print("2017 rows", len(d17), "features", len(c17), flush=True)
    d18, c18 = load18(); print("2018 kept rows", len(d18), "features", len(c18), flush=True)
    assert len(c17) == len(c18), (len(c17), len(c18))
    with open(OUT / "alignment.txt", "w", encoding="utf-8") as fh:
        for a, b in zip(c17, c18): fh.write(f"{a}\t{b}\n")
    names = [f"f{i:02d}_{re.sub('[^A-Za-z0-9]+','_',b)}" for i, b in enumerate(c18)]
    for d, c, tag in ((d17, c17, "d17"), (d18, c18, "d18")):
        X = d[c].apply(pd.to_numeric, errors="coerce").astype("float64")
        X.columns = names
        X["family"] = d["Label"].map(family).values
        X = X[X["family"].notna()]
        X = X.replace([np.inf, -np.inf], np.nan).dropna()
        # cap each family before saving
        parts = [g.sample(min(len(g), ATTACK_CAP), random_state=0) for _, g in X.groupby("family")]
        X = pd.concat(parts, ignore_index=True)
        print(tag, X["family"].value_counts().to_dict(), flush=True)
        X.to_pickle(OUT / f"{tag}.pkl")

if __name__ == "__main__":
    main()
