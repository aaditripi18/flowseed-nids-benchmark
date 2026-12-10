"""FLOWSEED Phase 3, gate P3-G0 (pilot/GATES.md Amendment A4): is there still a >= 8-point macro-F1 gap between
an oracle and the best 100-label method on a real NetFlow-v3 network under a time-ordered split?

Standalone: downloads its own dataset from UQ, needs no other file. Runs on a Kaggle T4 GPU session (internet on).
Results are appended row by row to OUT_DIR/g0_results.csv, so a stopped session keeps every finished row, and a
re-run skips rows already present in that file.

Local smoke test:  python g0_run.py --dataset NF-UNSW-NB15-v3 --seeds 0 --smoke --zip path/to/NF-UNSW-NB15-v3.zip
"""
import argparse, csv, io, json, os, platform, subprocess, sys, time, zipfile, urllib.request
from pathlib import Path

UQ = {  # name -> UQ RDM dataset uuid and expected zip size in bytes (Amendment A4)
    "NF-UNSW-NB15-v3": ("abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f", 110825147),
    "NF-ToN-IoT-v3": ("343e2e8c-6e6e-4a0c-813d-a46acea1b7f4", 417476635),
    "NF-BoT-IoT-v3": ("db0187cc-1f78-4215-8e34-303364498866", 72956946),
    "NF-CSE-CIC-IDS2018-v3": ("4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22", 780113687),
}
ON_KAGGLE = Path("/kaggle/working").exists()
DROP_EXACT = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS",
              "FLOW_END_MILLISECONDS", "Label", "Attack", "Dataset", "FLOW_ID"}
TIME_COL = "FLOW_START_MILLISECONDS"
TEST_CAP, ORACLE_CAP, N_UNL = 500_000, 500_000, 20_000
TFM_PIN = ["tabpfn==10.3.0", "tabicl==2.2.1"]
PFN_FILE = "tabpfn-v2-classifier-v2_default.ckpt"
ICL_FILE = "tabicl-classifier-v2-20260212.ckpt"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(name: str, dest: Path) -> Path:
    """Download the UQ zip with resume: each attempt gets a fresh presigned URL and continues from the bytes on disk."""
    uuid, size = UQ[name]
    z = dest / f"{name}.zip"
    log("downloading", name, size, "bytes")
    for attempt in range(1, 21):
        have = z.stat().st_size if z.exists() else 0
        if have == size:
            return z
        assert have < size, f"size {have} > {size}: the UQ file changed; stop and report"
        try:
            meta = json.load(urllib.request.urlopen(f"https://api.rdm.uq.edu.au/datasets/{uuid}/download", timeout=60))
            req = urllib.request.Request(meta["url"], headers={"Range": f"bytes={have}-{size - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(z, "ab") as f:
                if have and r.status != 206:
                    f.truncate(0); have = 0
                last = time.time()
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b); have += len(b)
                    if time.time() - last > 60:
                        log(f"  {have / 1e6:.0f} / {size / 1e6:.0f} MB"); last = time.time()
        except Exception as e:  # noqa: BLE001
            log(f"  attempt {attempt} interrupted at {have} bytes: {e!r}; retrying")
            time.sleep(min(60, 5 * attempt))
    raise SystemExit(f"download of {name} failed after 20 attempts at {z.stat().st_size} of {size} bytes")


def load(zpath: Path, smoke: bool):
    import numpy as np, pandas as pd
    with zipfile.ZipFile(zpath) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv") and "features" not in n.lower().rsplit("/", 1)[-1]]
        assert len(csvs) == 1, csvs
        with zf.open(csvs[0]) as fh:
            head = pd.read_csv(fh, nrows=5)
        cols = list(head.columns)
        assert TIME_COL in cols and "Label" in cols, cols
        feats = [c for c in cols if c not in DROP_EXACT and pd.api.types.is_numeric_dtype(head[c])]
        use = feats + [TIME_COL, "Label"] + (["Attack"] if "Attack" in cols else [])
        dtypes = {c: "float32" for c in feats}
        dtypes.update({TIME_COL: "float64", "Label": "int8"})
        xs, ts, ys, fs, fam_codes = [], [], [], [], {}
        with zf.open(csvs[0]) as fh:  # chunk-wise, transformed in place: peak RAM ~2x the final float32 matrix
            for i, ch in enumerate(pd.read_csv(fh, usecols=use, dtype=dtypes, chunksize=1_000_000)):
                if "Attack" in ch:
                    fs.append(np.array([fam_codes.setdefault(v, len(fam_codes)) for v in ch.pop("Attack")],
                                       dtype=np.int16))
                ts.append(ch.pop(TIME_COL).to_numpy())
                ys.append(ch.pop("Label").to_numpy())
                x = ch[feats].to_numpy(np.float32)
                del ch
                np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                sg = np.sign(x)
                np.abs(x, out=x); np.log1p(x, out=x); x *= sg
                del sg
                xs.append(x)
                if smoke and i >= 1:
                    break
    t = np.concatenate(ts); del ts
    order = np.argsort(t, kind="stable"); del t
    y = np.concatenate(ys).astype(int)[order]; del ys
    X = np.concatenate(xs); del xs
    X = X[order]
    fam = None
    if fs:
        names = np.array(sorted(fam_codes, key=fam_codes.get), dtype=object)
        fam = names[np.concatenate(fs)[order]]
    return X, y, fam, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(UQ))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--no-tfm", action="store_true", help="skip TabPFN/TabICL (local CPU checks only)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    out = Path("/kaggle/working") if ON_KAGGLE else Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path("/kaggle/tmp") if ON_KAGGLE else out
    tmp.mkdir(parents=True, exist_ok=True)

    if ON_KAGGLE and not a.no_tfm:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *TFM_PIN], check=True)
    import numpy as np
    def peak_gb():  # process peak resident memory so far (Linux ru_maxrss is in KiB)
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        except ImportError:
            try:
                import psutil
                return psutil.Process().memory_info().peak_wset / 1e9
            except Exception:
                return float("nan")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.semi_supervised import SelfTrainingClassifier
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, matthews_corrcoef

    env = {"dataset": a.dataset, "seeds": seeds, "smoke": a.smoke, "python": platform.python_version(),
           "kaggle": ON_KAGGLE}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:  # noqa: BLE001
        env["torch"] = f"missing: {e}"
    log("env", env)

    t0 = time.time()
    z = Path(a.zip) if a.zip else fetch(a.dataset, tmp)
    X, y, fam, feats = load(z, a.smoke)
    n = len(y); p_end, g_end = int(0.6 * n), int(0.7 * n)
    Xp, yp, Xt, yt = X[:p_end], y[:p_end], X[g_end:], y[g_end:]
    famt = fam[g_end:] if fam is not None else None
    env.update(n=n, n_features=len(feats), features=feats, pool=len(yp), test=len(yt),
               pool_attack=float(yp.mean()), test_attack=float(yt.mean()), load_secs=round(time.time() - t0, 1))
    log("data", {k: env[k] for k in ("n", "n_features", "pool", "test", "pool_attack", "test_attack", "load_secs")})
    (out / "g0_env.json").write_text(json.dumps(env, indent=1, default=str))
    if len(np.unique(yt)) < 2 or len(np.unique(yp)) < 2:
        log("NOT SCORABLE: one class only in pool or test window (Amendment A4)")
        (out / "g0_NOT_SCORABLE.txt").write_text(f"{a.dataset}: one class only in pool or test window\n")
        return

    sc = StandardScaler().fit(Xp[np.random.default_rng(0).choice(len(yp), min(len(yp), 1_000_000), replace=False)])
    res_path = out / "g0_results.csv"
    done = set()
    if res_path.exists():
        with open(res_path, newline="") as f:
            done = {(int(r["seed"]), r["method"], r["model"]) for r in csv.DictReader(f)}
    fields = ["dataset", "seed", "method", "model", "f1", "auc", "prauc", "mcc", "n_train", "n_test", "secs",
              "peak_rss_gb", "fam_recall"]

    def write(row):
        new = not res_path.exists()
        with open(res_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)

    def models(seed):
        return {"hgb": lambda: HistGradientBoostingClassifier(max_iter=300, random_state=seed),
                "mlp": lambda: MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=40, early_stopping=True,
                                             random_state=seed, batch_size=512)}

    def tfms(seed):
        if a.no_tfm:
            return {}
        from huggingface_hub import hf_hub_download
        from tabpfn import TabPFNClassifier
        from tabicl import TabICLClassifier
        dev = "cuda" if env.get("cuda") else "cpu"
        pfn = hf_hub_download("Prior-Labs/TabPFN-v2-clf", PFN_FILE)
        return {"tabpfn": lambda: TabPFNClassifier(model_path=pfn, device=dev, random_state=seed),
                "tabicl": lambda: TabICLClassifier(checkpoint_version=ICL_FILE, device=dev, random_state=seed)}

    def proba(m, Xb, bs):
        return np.concatenate([m.predict_proba(Xb[i:i + bs])[:, 1] for i in range(0, len(Xb), bs)])

    for seed in seeds:
        rng = np.random.default_rng(seed)
        te = np.random.default_rng(seed + 500).choice(len(yt), min(5_000 if a.smoke else TEST_CAP, len(yt)), replace=False)
        Xte, yte = sc.transform(Xt[te]), yt[te]
        fte = famt[te] if famt is not None else None
        pos, neg = np.flatnonzero(yp == 1), np.flatnonzero(yp == 0)
        kp, kn = min(50, len(pos)), min(50, len(neg))
        kp, kn = (100 - kn, kn) if kn < 50 else ((kp, 100 - kp) if kp < 50 else (kp, kn))
        k100 = np.concatenate([rng.choice(pos, kp, replace=False), rng.choice(neg, kn, replace=False)])
        orc = rng.choice(len(yp), min(50_000 if a.smoke else ORACLE_CAP, len(yp)), replace=False)
        unl = rng.choice(np.setdiff1d(np.arange(len(yp)), k100), min(N_UNL, len(yp) - 100), replace=False)
        Xk, yk = sc.transform(Xp[k100]), yp[k100]
        jobs = []
        for mname, mk in models(seed).items():
            jobs += [("ORACLE", mname, mk, "oracle"), ("TGT100", mname, mk, "k"), ("SSL100", mname, mk, "ssl")]
        for mname, mk in tfms(seed).items():
            jobs.append((mname.upper() + "100", mname, mk, "k"))
        for meth, mname, mk, kind in jobs:
            if (seed, meth, mname) in done:
                continue
            ts = time.time()
            if kind == "oracle":
                Xa, ya = sc.transform(Xp[orc]), yp[orc]
                m = mk().fit(Xa, ya)
            elif kind == "ssl":
                Xa = np.vstack([Xk, sc.transform(Xp[unl])]); ya = np.concatenate([yk, -np.ones(len(unl), int)])
                m = SelfTrainingClassifier(mk(), threshold=0.95, max_iter=10).fit(Xa, ya)
            else:
                Xa, ya = Xk, yk
                m = mk().fit(Xa, ya)
            pr = proba(m, Xte, 10_000 if mname in ("tabpfn", "tabicl") else 200_000)
            yh = (pr >= 0.5).astype(int)
            fr = {}
            if fte is not None:
                for c in np.unique(fte):
                    msk = fte == c
                    fr[str(c)] = round(float((yh[msk] == yte[msk]).mean()), 4)
            row = dict(dataset=a.dataset, seed=seed, method=meth, model=mname,
                       f1=f1_score(yte, yh, average="macro"), auc=roc_auc_score(yte, pr),
                       prauc=average_precision_score(yte, pr), mcc=matthews_corrcoef(yte, yh),
                       n_train=len(ya) if kind != "ssl" else len(yk), n_test=len(yte),
                       secs=round(time.time() - ts, 1),
                       peak_rss_gb=round(peak_gb(), 2), fam_recall=json.dumps(fr))
            write(row)
            log(meth, mname, "seed", seed, "f1", round(row["f1"], 4), "secs", row["secs"])
    log("DONE total secs", round(time.time() - t0, 1))
    (out / "g0_DONE.txt").write_text(f"done {time.ctime()}\n")


if __name__ == "__main__":
    main()
