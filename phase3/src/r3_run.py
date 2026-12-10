"""FLOWSEED Phase 3, Round 3 (pilot/GATES.md Amendment A8, benchmark study; task and split per A5/A6)
(random, margin, k-center, TypiClust, ProbCover, MaxHerding; all with the same encoder, propagation and backbones) and
few-label learners (target-only, self-training, label spreading, TabPFN v2, TabICL v2) on one NetFlow-v3 dataset, for
the given seeds and label budgets. Also logs the Theorem 1 / Theorem 3 checks (gate P3-G1) and per-stage times.

Standalone: downloads its own dataset from UQ, needs no other file. Runs on a Kaggle T4 GPU session (internet on).
Results are appended row by row to OUT_DIR/r2_results.csv; a re-run skips rows already present in that file.

Local smoke test:  python r2_run.py --dataset NF-UNSW-NB15-v3 --seeds 0 --smoke --no-tfm --zip path/to/NF-UNSW-NB15-v3.zip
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


class Const:
    """Used when the labelled set holds a single family: always predicts it."""
    def __init__(self, c):
        self.classes_ = [c]

    def predict_proba(self, X):
        import numpy as np
        return np.ones((len(X), 1))


# ----------------------------------------------------------------------------------------------------------------
# FLOWSEED and the selection baselines (pilot/GATES.md Amendment A7). Everything below works on torch tensors on DEV.
# ----------------------------------------------------------------------------------------------------------------
CFG = dict(d=32, hidden=256, steps=2000, batch=4096, lr=1e-3, tau=1.0, corrupt=0.3, m=2 ** 14, k=32, c=1.0,
           km_sample=1_000_000, km_iters=20, n_sub=100_000, eps_sample=20_000, pseudo_cap=200_000, margin_rounds=5,
           margin_warm=10, typ_nn=20, typ_cap=20_000)
SMOKE_CFG = dict(steps=100, m=2 ** 10, km_sample=100_000, n_sub=5_000, eps_sample=2_000, pseudo_cap=20_000)


def dist(a, b):
    """Euclidean distances between rows of a and rows of b, fp32."""
    import torch
    a = a.float(); b = b.float()
    return (a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1)[None, :] - 2 * a @ b.T).clamp_min_(0).sqrt_()


def chunks(n, s):
    for i in range(0, n, s):
        yield i, min(n, i + s)


def train_encoder(Xq, seed, cfg, dev):
    """S1: SCARF-style contrastive encoder (30% of features replaced by values from other rows, InfoNCE)."""
    import numpy as np, torch, torch.nn as nn
    torch.manual_seed(seed)
    p = Xq.shape[1]
    enc = nn.Sequential(nn.Linear(p, cfg["hidden"]), nn.ReLU(), nn.Linear(cfg["hidden"], cfg["hidden"]), nn.ReLU(),
                        nn.Linear(cfg["hidden"], cfg["d"])).to(dev)
    head = nn.Sequential(nn.Linear(cfg["d"], 64), nn.ReLU(), nn.Linear(64, cfg["d"])).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=cfg["lr"])
    rng = np.random.default_rng(seed + 1000)
    bs = cfg["batch"]
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    for step in range(cfg["steps"]):
        x = torch.from_numpy(Xq[rng.integers(0, len(Xq), bs)]).to(dev)
        donor = torch.from_numpy(Xq[rng.integers(0, len(Xq), bs)]).to(dev)
        mask = torch.rand(x.shape, device=dev) < cfg["corrupt"]
        xc = torch.where(mask, donor, x)
        with torch.autocast(device_type="cuda", enabled=amp):
            h1 = nn.functional.normalize(head(enc(x)), dim=1)
            h2 = nn.functional.normalize(head(enc(xc)), dim=1)
            logits = h1 @ h2.T / cfg["tau"]
            tgt = torch.arange(bs, device=dev)
            loss = (nn.functional.cross_entropy(logits, tgt) + nn.functional.cross_entropy(logits.T, tgt)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    enc.eval()
    return enc, loss.item()


def encode(enc, Xq, dev, bs=262_144):
    import torch
    out = []
    with torch.no_grad():
        for i, j in chunks(len(Xq), bs):
            out.append(enc(torch.from_numpy(Xq[i:j]).to(dev)).half())
    return torch.cat(out)


def kmeans(Z, m, seed, iters, sample, dev):
    """Lloyd k-means on a uniform sample of the pool (empty clusters re-seeded), then returns centroids."""
    import numpy as np, torch
    rng = np.random.default_rng(seed + 2000)
    S = Z[torch.from_numpy(rng.choice(len(Z), min(sample, len(Z)), replace=False)).to(Z.device)].float()
    C = S[torch.from_numpy(rng.choice(len(S), m, replace=False)).to(Z.device)].clone()
    for _ in range(iters):
        a = torch.cat([dist(S[i:j], C).argmin(1) for i, j in chunks(len(S), 16_384)])
        cnt = torch.bincount(a, minlength=m).float()
        newC = torch.zeros_like(C).index_add_(0, a, S)
        ok = cnt > 0
        C[ok] = newC[ok] / cnt[ok, None]
        empty = (~ok).nonzero().flatten()
        if len(empty):
            C[empty] = S[torch.from_numpy(rng.choice(len(S), len(empty), replace=False)).to(Z.device)]
    return C


def assign(Z, C, bs=16_384):
    """Final assignment pass over the whole pool: cluster id and distance to its centroid per flow."""
    import torch
    A, D = [], []
    for i, j in chunks(len(Z), bs):
        dm, am = dist(Z[i:j], C).min(1); A.append(am); D.append(dm)
    return torch.cat(A), torch.cat(D)


def cluster_stats(A, D, m):
    """w_j counts, q_j = max member distance, medoid_j = pool index of the member nearest the centroid."""
    import numpy as np, torch
    w = torch.bincount(A, minlength=m).float()
    q = torch.zeros(m, device=A.device).scatter_reduce(0, A, D, "amax", include_self=True)
    a, d = A.cpu().numpy(), D.cpu().numpy()
    o = np.lexsort((d, a))
    first = np.r_[True, a[o][1:] != a[o][:-1]]
    med = np.full(m, -1, dtype=np.int64)
    med[a[o][first]] = o[first]
    return w, q, med


def rho_of(C, k):
    """A7 item 2: rho_j = distance from centroid j to its k-th nearest other centroid."""
    import torch
    return torch.cat([dist(C[i:j], C).topk(k + 1, largest=False).values[:, k] for i, j in chunks(len(C), 2048)])


def greedy_flowseed(C, w, q, rho, med, c, Bmax, n):
    """S4: greedy weighted max-coverage on centroids with the certified cover A[j,j'] = d(mu_j,mu_j') <= c rho_j' - q_j - q_j'.
    Returns chosen clusters, the certified coverage curve, and how many picks fell back (zero certified gain)."""
    import torch
    m = len(C)
    valid = torch.from_numpy(med >= 0).to(C.device)
    Acov = torch.cat([(dist(C[i:j], C) <= c * rho[None, :] - q[i:j, None] - q[None, :]) for i, j in chunks(m, 2048)])
    Af = Acov.half() if C.is_cuda else Acov.float()
    covered = torch.zeros(m, dtype=torch.bool, device=C.device)
    chosen, curve, fallback = [], [], 0
    taken = torch.zeros(m, dtype=torch.bool, device=C.device)
    for b in range(Bmax):
        gain = ((w * (~covered)).to(Af.dtype) @ Af).float()
        gain[~valid | taken] = -1
        j = int(gain.argmax())
        if gain[j] <= 0:  # A7 item 4: no certified gain left -> heaviest uncovered, untaken cluster
            alt = (w * (~covered)).clone(); alt[~valid | taken] = -1
            j = int(alt.argmax()); fallback += 1
        chosen.append(j); taken[j] = True
        covered |= Acov[:, j]
        curve.append(float((w * covered).sum()) / n)
    return chosen, curve, fallback


def kcenter(Z, B, seed):
    import numpy as np, torch
    rng = np.random.default_rng(seed + 3000)
    sel = [int(rng.integers(len(Z)))]
    mind = torch.cat([dist(Z[i:j], Z[sel[0]:sel[0] + 1])[:, 0] for i, j in chunks(len(Z), 1 << 21)])
    for _ in range(B - 1):
        s = int(mind.argmax()); sel.append(s)
        mind = torch.minimum(mind, torch.cat([dist(Z[i:j], Z[s:s + 1])[:, 0] for i, j in chunks(len(Z), 1 << 21)]))
    return np.array(sel)


def typiclust(Z, B, seed, cfg, dev):
    """TypiClust (Hacohen et al. 2022) initial-pool form: k-means with K=B, then per cluster the most typical flow
    (typicality = 1 / mean distance to its 20 nearest neighbours, among at most 20k sampled members)."""
    import numpy as np, torch
    rng = np.random.default_rng(seed + 4000)
    C = kmeans(Z, B, seed + 4000, cfg["km_iters"], cfg["km_sample"], dev)
    A, _ = assign(Z, C)
    A = A.cpu().numpy()
    order = np.argsort(A, kind="stable"); bounds = np.searchsorted(A[order], np.arange(B + 1))
    sel = []
    for c in range(B):
        mem = order[bounds[c]:bounds[c + 1]]
        if len(mem) == 0:
            continue
        if len(mem) > cfg["typ_cap"]:
            mem = rng.choice(mem, cfg["typ_cap"], replace=False)
        if len(mem) == 1:
            sel.append(int(mem[0])); continue
        zz = Z[torch.from_numpy(mem).to(Z.device)]
        kk = min(cfg["typ_nn"], len(mem) - 1)
        mdist = torch.cat([dist(zz[i:j], zz).topk(kk + 1, largest=False).values[:, 1:].mean(1)
                           for i, j in chunks(len(mem), 4096)])
        sel.append(int(mem[int(mdist.argmin())]))
    while len(sel) < B:  # empty clusters: fill uniformly
        s = int(rng.integers(len(Z)))
        if s not in sel:
            sel.append(s)
    return np.array(sel)


def probcover(Zs, sub_idx, B, seed, cfg, dev):
    """ProbCover (Yehuda et al. 2022) on a uniform subsample: delta = largest radius with >= 95% purity w.r.t.
    k-means (K=B) pseudo-classes, i.e. the 5th percentile of each point's distance to its nearest other-cluster point;
    then greedy max coverage of delta-balls (gains recomputed in chunks)."""
    import numpy as np, torch
    C = kmeans(Zs, B, seed + 5000, cfg["km_iters"], len(Zs), dev)
    lab, _ = assign(Zs, C)
    mdiff = torch.cat([torch.where(lab[i:j, None] != lab[None, :], dist(Zs[i:j], Zs), torch.inf).min(1).values
                       for i, j in chunks(len(Zs), 1024)])
    delta = float(torch.quantile(mdiff[torch.isfinite(mdiff)].float(), 0.05))
    unc = torch.ones(len(Zs), dtype=torch.bool, device=Zs.device)
    sel = []
    rng = np.random.default_rng(seed + 5000)
    for _ in range(B):
        gain = torch.zeros(len(Zs), device=Zs.device)
        for i, j in chunks(len(Zs), 2048):
            gain += ((dist(Zs[i:j], Zs) <= delta) & unc[i:j, None]).sum(0).float()
        gain[sel] = -1
        v = int(gain.argmax())
        if gain[v] <= 0:
            rest = np.setdiff1d(np.arange(len(Zs)), sel); v = int(rng.choice(rest))
        sel.append(v)
        unc &= dist(Zs, Zs[v:v + 1])[:, 0] > delta
    return sub_idx[np.array(sel)], delta


def maxherding(Zs, sub_idx, B, cfg):
    """MaxHerding (Bae et al. 2024) on a uniform subsample: Gaussian kernel, sigma = median distance to the 32nd
    nearest neighbour; greedy maximisation of sum_u max_{v in L} k(u, v)."""
    import numpy as np, torch
    sig = float(torch.cat([dist(Zs[i:j], Zs).topk(33, largest=False).values[:, 32] for i, j in chunks(len(Zs), 4096)]).median())
    cur = torch.zeros(len(Zs), device=Zs.device)
    sel = []
    for _ in range(B):
        gain = torch.zeros(len(Zs), device=Zs.device)
        for i, j in chunks(len(Zs), 2048):
            K = torch.exp(-dist(Zs[i:j], Zs).pow(2) / (2 * sig ** 2))
            gain += (K - cur[i:j, None]).clamp_min(0).sum(0)
        gain[sel] = -1
        v = int(gain.argmax()); sel.append(v)
        cur = torch.maximum(cur, torch.exp(-dist(Zs, Zs[v:v + 1])[:, 0].pow(2) / (2 * sig ** 2)))
    return sub_idx[np.array(sel)], sig


def propagate(Zq, Za, ra, ya, K, bs=131_072):
    """S6: covering anchors = balls ||z - z_a|| <= r_a. Propagated if covered and all covering anchors agree.
    Returns covered (bool), propagated (bool), label (int, -1 if not), weight 1 - min_a d/r_a over covering anchors."""
    import torch
    Y = torch.nn.functional.one_hot(torch.as_tensor(ya, device=Za.device), K).float()
    cov, prop, lab, wt = [], [], [], []
    for i, j in chunks(len(Zq), bs):
        Dn = dist(Zq[i:j], Za) / ra[None, :]
        inb = Dn <= 1
        cnt = inb.float() @ Y
        nl = (cnt > 0).sum(1)
        cv = inb.any(1); pr = cv & (nl == 1)
        cov.append(cv); prop.append(pr)
        lab.append(torch.where(pr, cnt.argmax(1), torch.full_like(nl, -1)))
        wt.append(torch.where(cv, 1 - torch.where(inb, Dn, torch.inf).min(1).values, torch.zeros_like(Dn[:, 0])))
    return torch.cat(cov), torch.cat(prop), torch.cat(lab), torch.cat(wt)


def impurity(Zs_eval, ys_eval, Z, y_pool, r_pool, bs=8_192):
    """eps on an evaluation sample S: flow s is impure if SOME pool flow a with ||z_s - z_a|| <= r_a has y_a != y_s."""
    import torch
    imp = torch.zeros(len(Zs_eval), dtype=torch.bool, device=Z.device)
    for i, j in chunks(len(Z), bs):
        inb = dist(Zs_eval, Z[i:j]) <= r_pool[None, i:j]
        imp |= (inb & (y_pool[None, i:j] != ys_eval[:, None])).any(1)
    return imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(UQ))
    ap.add_argument("--curve-seeds", default="", help="A8 item 4: all arms at B=20/200/500, -PLAIN also at 50/100")
    ap.add_argument("--plain-seeds", default="", help="A8 item 3a: -PLAIN arms at B=50/100 only")
    ap.add_argument("--iid-seeds", default="", help="A8 item 5: random 60/40 split check")
    ap.add_argument("--pc-curve-seeds", default="", help="A9 fix: ProbCover with K=B at 20/50/200 (+ -PLAIN 20-200)")
    ap.add_argument("--pc-b50-seeds", default="", help="A9 fix: ProbCover with K=B at 50 (+ -PLAIN 50)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--no-tfm", action="store_true", help="skip TabPFN/TabICL (local CPU checks only)")
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(",") if x.strip() != ""]
    curve, plain, iid = ints(a.curve_seeds), ints(a.plain_seeds), ints(a.iid_seeds)
    pcc, pcb = ints(a.pc_curve_seeds), ints(a.pc_b50_seeds)
    pcfix = bool(pcc or pcb)
    assert curve or plain or iid or pcfix, "no seeds given"
    assert not (pcfix and (curve or plain or iid)), "A9 fix notebooks run the ProbCover fix only"
    PFX = "r3pc" if pcfix else "r3"
    cfg = dict(CFG, **(SMOKE_CFG if a.smoke else {}))
    out = Path("/kaggle/working") if ON_KAGGLE else Path(__file__).resolve().parent / "out_r3"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path("/kaggle/tmp") if ON_KAGGLE else out
    tmp.mkdir(parents=True, exist_ok=True)

    if ON_KAGGLE and not a.no_tfm:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *TFM_PIN], check=True)
    import numpy as np, torch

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
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading
    from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, matthews_corrcoef

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = {"dataset": a.dataset, "pc_curve_seeds": pcc, "pc_b50_seeds": pcb, "curve_seeds": curve, "plain_seeds": plain, "iid_seeds": iid, "smoke": a.smoke,
           "cfg": cfg, "python": platform.python_version(), "kaggle": ON_KAGGLE, "torch": torch.__version__,
           "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
           "amendment": "A8 Round 3 (A5 families; A6 per-family chronological split, iid split check); A9 ProbCover K=B per budget"}
    log("env", env)

    t0 = time.time()
    z = Path(a.zip) if a.zip else fetch(a.dataset, tmp)
    X, _, fam, feats = load(z, a.smoke)
    assert fam is not None, "no Attack column"
    names = sorted(set(fam.tolist()))
    y = np.searchsorted(np.array(names, dtype=object), fam).astype(int)
    del fam
    K = len(names)
    n = len(y)
    pi, ti = [], []  # A6 item 1: per-family chronological split (rows already sorted by start time)
    for c in range(K):
        ii = np.flatnonzero(y == c); nf = len(ii)
        pi.append(ii[:int(0.6 * nf)]); ti.append(ii[int(0.7 * nf):])
    pi, ti = np.sort(np.concatenate(pi)), np.sort(np.concatenate(ti))
    Xp, yp, Xt, yt = X[pi], y[pi], X[ti], y[ti]
    del X, y, pi, ti
    env.update(n=n, n_features=len(feats), features=feats, families=names, load_secs=round(time.time() - t0, 1))

    res_path = out / f"{PFX}_results.csv"
    done = set()
    if res_path.exists():
        with open(res_path, newline="") as f:
            done = {(r["split"], int(r["seed"]), int(r["budget"]), r["method"], r["model"]) for r in csv.DictReader(f)}
    fields = ["dataset", "split", "seed", "budget", "method", "model", "f1", "auc", "prauc", "mcc", "n_train",
              "n_classes_train", "n_test_scored", "cov_pool", "cov_cert", "test_covered", "test_propagated",
              "test_prop_acc", "eps_S", "err_S", "eg_S", "bound1_S", "thm1_ok", "thm3_ok", "sel_secs", "fit_secs",
              "secs", "peak_rss_gb", "gpu_peak_gb", "fam_recall", "stage_secs", "note"]

    def write(row):
        new = not res_path.exists()
        with open(res_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})

    def models(seed):  # A5 items 7-8 settings, unchanged
        return {"hgb": lambda es=True: HistGradientBoostingClassifier(max_iter=300, random_state=seed,
                                                                      l2_regularization=1.0, max_leaf_nodes=15,
                                                                      **({} if es else {"early_stopping": False})),
                "mlp": lambda es=True: MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=40, early_stopping=es,
                                                     random_state=seed, batch_size=512)}

    def proba(m, Xb, bs):
        P = np.zeros((len(Xb), K), dtype=np.float32)
        cols = np.asarray(m.classes_, dtype=int)
        for i in range(0, len(Xb), bs):
            P[i:i + bs, cols] = np.nan_to_num(m.predict_proba(Xb[i:i + bs]), nan=0.0)
        empty = P.sum(1) == 0  # label spreading: flows with no labelled neighbour -> uniform over the model's classes
        P[np.ix_(empty, cols)] = 1.0 / len(cols)
        return P

    def fit(mk, Xa, ya):
        lab = ya[ya >= 0]
        u, cnt = np.unique(lab, return_counts=True)
        if len(u) < 2:
            return Const(int(lab[0])), "single labelled family: constant"
        es = bool(cnt.min() >= 2)
        return mk(es).fit(Xa, ya), ("" if es else "early stopping off (family with 1 labelled row)")

    def score(P, yte, sm, S):
        yh = P.argmax(1)
        fr = {names[c]: round(float((yh[yte == c] == c).mean()), 4) for c in np.unique(yte)}
        ys, Ps = yte[sm], P[sm][:, S].astype(np.float64)
        Ps = (Ps + 1e-12) / (Ps + 1e-12).sum(1, keepdims=True)
        return dict(f1=f1_score(ys, yh[sm], labels=S, average="macro", zero_division=0),
                    auc=roc_auc_score(ys, Ps, multi_class="ovr", average="macro", labels=S),
                    prauc=float(np.mean([average_precision_score(ys == c, Ps[:, j]) for j, c in enumerate(S)])),
                    mcc=matthews_corrcoef(ys, yh[sm]), fam_recall=json.dumps(fr), n_test_scored=int(sm.sum()))

    tfm = None
    if curve and not a.no_tfm:
        from huggingface_hub import hf_hub_download
        from tabpfn import TabPFNClassifier
        from tabicl import TabICLClassifier
        pfn = hf_hub_download("Prior-Labs/TabPFN-v2-clf", PFN_FILE)
        tfm = {"tabpfn": lambda seed: TabPFNClassifier(model_path=pfn, device=dev, random_state=seed),
               "tabicl": lambda seed: TabICLClassifier(checkpoint_version=ICL_FILE, device=dev, random_state=seed)}

    ALL_RULES = ["FLOWSEED", "RANDOM", "MARGIN", "KCENTER", "TYPICLUST", "PROBCOVER", "MAXHERDING"]

    def run_split(split, Xp, yp, Xt, yt, plans):
        cp, ct = np.bincount(yp, minlength=K), np.bincount(yt, minlength=K)
        S = [c for c in range(K) if cp[c] >= 20 and ct[c] >= 20]
        env[split] = dict(pool=len(yp), test=len(yt), pool_counts=dict(zip(names, cp.tolist())),
                          test_counts=dict(zip(names, ct.tolist())), scored=[names[c] for c in S])
        log("data", split, {k: env[split][k] for k in ("pool", "test", "scored")})
        (out / f"{PFX}_env.json").write_text(json.dumps(env, indent=1, default=str))
        assert len(S) >= 3, "fewer than 3 scored families"
        rng0 = np.random.default_rng(0)
        sc = StandardScaler().fit(Xp[rng0.choice(len(yp), min(len(yp), 1_000_000), replace=False)])
        t1 = time.time()
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10 ** 9, random_state=0)
        qt.fit(Xp[rng0.choice(len(yp), min(len(yp), 1_000_000), replace=False)])
        Xq = np.empty(Xp.shape, dtype=np.float32)
        for i, j in chunks(len(Xp), 1_000_000):
            Xq[i:j] = qt.transform(Xp[i:j])
        rankgauss_secs = round(time.time() - t1, 1)

        for seed, P_ in plans:
            ts = time.time()
            rng = np.random.default_rng(seed)
            te = np.random.default_rng(seed + 500).choice(len(yt), min(5_000 if a.smoke else TEST_CAP, len(yt)), replace=False)
            Xte, yte = sc.transform(Xt[te]), yt[te]
            sm = np.isin(yte, S)
            Xte_q = qt.transform(Xt[te]).astype(np.float32)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()

            def gpu_peak():
                return round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else float("nan")

            def base(B, meth, mn):
                return dict(dataset=a.dataset, split=split, seed=seed, budget=B, method=meth, model=mn)

            allB = sorted(set(P_["learn_B"]) | set(P_["full_B"]) | set(P_["plain_B"]))
            Bmax = allB[-1]
            # ---- learner baselines on uniform random labels (A5 item 3); same draws as Round 2 ----
            perm = rng.permutation(len(yp))
            orc = rng.choice(len(yp), min(50_000 if a.smoke else ORACLE_CAP, len(yp)), replace=False)
            unl_pool = perm[Bmax:Bmax + N_UNL]
            jobs = [(0, "ORACLE", mn, mk) for mn, mk in models(seed).items()] if P_["oracle"] else []
            for B in P_["learn_B"]:
                for mn, mk in models(seed).items():
                    jobs += [(B, l, mn, mk) for l in P_["learners"] if l in ("TGT", "SSL")]
                if "LS" in P_["learners"]:
                    jobs.append((B, "LS", "knn", None))
                if tfm and "TFM" in P_["learners"]:
                    jobs += [(B, "TABPFN", "tabpfn", tfm["tabpfn"]), (B, "TABICL", "tabicl", tfm["tabicl"])]
            for B, meth, mn, mk in jobs:
                if (split, seed, B, meth, mn) in done:
                    continue
                t = time.time(); note = ""
                if meth == "ORACLE":
                    Xa, ya = sc.transform(Xp[orc]), yp[orc]
                    m, note = fit(mk, Xa, ya)
                else:
                    kb = perm[:B]
                    Xk, yk = sc.transform(Xp[kb]), yp[kb]
                    if meth == "TGT":
                        Xa, ya = Xk, yk; m, note = fit(mk, Xa, ya)
                    elif meth in ("SSL", "LS"):
                        Xa = np.vstack([Xk, sc.transform(Xp[unl_pool])]); ya = np.concatenate([yk, -np.ones(len(unl_pool), int)])
                        if len(np.unique(yk)) < 2:
                            m, note = Const(int(yk[0])), "single labelled family: constant"
                        elif meth == "SSL":
                            es = bool(np.unique(yk, return_counts=True)[1].min() >= 2)
                            m = SelfTrainingClassifier(mk(es), threshold=0.95, max_iter=10).fit(Xa, ya)
                            note = "" if es else "early stopping off (family with 1 labelled row)"
                        else:
                            m = LabelSpreading(kernel="knn", n_neighbors=7, max_iter=30).fit(Xa, ya)
                    else:  # TABPFN / TABICL (A5 item 4: TabPFN keeps the 10 most frequent labelled families)
                        Xa, ya = Xk, yk
                        if mn == "tabpfn":
                            u, cnt = np.unique(ya, return_counts=True)
                            if len(u) > 10:
                                keep = sorted(u, key=lambda c: (-cnt[list(u).index(c)], names[c]))[:10]
                                msk = np.isin(ya, keep)
                                note = f"tabpfn kept 10 of {len(u)} labelled families, dropped {int((~msk).sum())} rows"
                                Xa, ya = Xa[msk], ya[msk]
                        if len(np.unique(ya)) < 2:
                            m, note = Const(int(ya[0])), "single labelled family: constant"
                        else:
                            m = mk(seed).fit(Xa, ya)
                P = proba(m, Xte, 10_000 if mn in ("tabpfn", "tabicl") else 200_000)
                row = dict(base(B, meth, mn), n_train=int((ya >= 0).sum()), n_classes_train=len(np.unique(ya[ya >= 0])),
                           fit_secs=round(time.time() - t, 1), secs=round(time.time() - t, 1),
                           peak_rss_gb=round(peak_gb(), 2), gpu_peak_gb=gpu_peak(), note=note, **score(P, yte, sm, S))
                write(row)
                log(split, meth, B, mn, "seed", seed, "macroF1", round(row["f1"], 4), "secs", row["secs"], note)

            # ---- selection rules: shared encoder; full pipeline (propagation) and -PLAIN (A8 item 3a) ----
            want = [(B, s, sfx) for B in allB for s in ALL_RULES for sfx in ("", "-PLAIN")
                    if (sfx == "" and B in P_["full_B"] and s in P_["full_rules"])
                    or (sfx == "-PLAIN" and B in P_["plain_B"] and s in P_["plain_rules"])]
            todo = [w_ for w_ in want if any((split, seed, w_[0], w_[1] + w_[2], mn) not in done for mn in ("hgb", "mlp"))]
            if not todo:
                continue
            rules = {s for _, s, _ in todo}
            need_full = any(sfx == "" for _, _, sfx in todo)
            st = {"rankgauss": rankgauss_secs}
            t = time.time(); enc, last_loss = train_encoder(Xq, seed, cfg, dev); st["s1_train"] = round(time.time() - t, 1)
            t = time.time(); Z = encode(enc, Xq, dev); Zt = encode(enc, Xte_q, dev); st["s1_encode"] = round(time.time() - t, 1)
            t = time.time(); C = kmeans(Z, cfg["m"], seed, cfg["km_iters"], cfg["km_sample"], dev); st["s2_kmeans"] = round(time.time() - t, 1)
            t = time.time(); Acl, Dcl = assign(Z, C); w, q, med = cluster_stats(Acl, Dcl, cfg["m"]); st["s2_assign"] = round(time.time() - t, 1)
            t = time.time(); rho = rho_of(C, cfg["k"]); st["s3_rho"] = round(time.time() - t, 1)
            r_pool = cfg["c"] * rho[Acl]
            yp_t = torch.from_numpy(yp).to(dev)
            ev = np.random.default_rng(seed + 600).choice(len(yp), min(cfg["eps_sample"], len(yp)), replace=False)
            eps_S = float("nan")
            if need_full:
                t = time.time(); imp = impurity(Z[torch.from_numpy(ev).to(dev)], yp_t[torch.from_numpy(ev).to(dev)], Z, yp_t, r_pool)
                st["eps"] = round(time.time() - t, 1); eps_S = float(imp.float().mean())
            sub = np.random.default_rng(seed + 700).choice(len(yp), min(cfg["n_sub"], len(yp)), replace=False)
            Zs = Z[torch.from_numpy(sub).to(dev)]
            log(split, "seed", seed, "S1-S3 done", st, "encoder loss", round(last_loss, 3), "eps_S", round(eps_S, 4))

            sels, sel_secs, cert_curve, extra = {}, {}, None, {}
            if "FLOWSEED" in rules:
                t = time.time(); chosen, cert_curve, fb = greedy_flowseed(C, w, q, rho, med, cfg["c"], Bmax, len(yp))
                sels["FLOWSEED"] = med[np.array(chosen)]; sel_secs["FLOWSEED"] = round(time.time() - t, 1)
                extra["FLOWSEED"] = f"certified-gain fallbacks {fb}; cert cov@{Bmax} {cert_curve[-1]:.4f}"
            sels["RANDOM"] = np.random.default_rng(seed + 800).permutation(len(yp))[:Bmax]; sel_secs["RANDOM"] = 0.0
            if "KCENTER" in rules:
                t = time.time(); sels["KCENTER"] = kcenter(Z, Bmax, seed); sel_secs["KCENTER"] = round(time.time() - t, 1)
            if "MAXHERDING" in rules:
                t = time.time(); mh, sig = maxherding(Zs, sub, Bmax, cfg); sels["MAXHERDING"] = mh
                sel_secs["MAXHERDING"] = round(time.time() - t, 1); extra["MAXHERDING"] = f"sigma {sig:.4g} on {len(sub)} flows"
            nested = {"FLOWSEED", "RANDOM", "KCENTER", "MAXHERDING"} & rules  # ProbCover is per budget (A9)

            for B in allB:
                todoB = [(s, sfx) for b_, s, sfx in todo if b_ == B]
                if not todoB:
                    continue
                rB = {s for s, _ in todoB}
                anchors = {s: sels[s][:B] for s in nested if s in rB}
                if "PROBCOVER" in rB:  # A9: delta from k-means with K=B at every budget (A7 item 9)
                    t = time.time(); pc, delta = probcover(Zs, sub, B, seed, cfg, dev); anchors["PROBCOVER"] = pc
                    sel_secs["PROBCOVER"] = round(time.time() - t, 1); extra["PROBCOVER"] = f"delta {delta:.4g} on {len(sub)} flows (K=B)"
                if "TYPICLUST" in rB:
                    t = time.time(); anchors["TYPICLUST"] = typiclust(Z, B, seed, cfg, dev); sel_secs["TYPICLUST"] = round(time.time() - t, 1)
                if "MARGIN" in rB:  # Bahri et al.: 10 random warm-start labels, then 5 rounds of lowest top-2 margin of HGB
                    t = time.time(); mrng = np.random.default_rng(seed + 900)
                    msel = list(mrng.choice(len(yp), cfg["margin_warm"], replace=False))
                    Xsub = sc.transform(Xp[sub])
                    per = int(np.ceil((B - len(msel)) / cfg["margin_rounds"]))
                    while len(msel) < B:
                        ym = yp[msel]; take = min(per, B - len(msel))
                        cand = np.setdiff1d(np.arange(len(sub)), np.flatnonzero(np.isin(sub, msel)))
                        if len(np.unique(ym)) < 2:
                            pick = mrng.choice(cand, take, replace=False)
                        else:
                            mm, _ = fit(models(seed)["hgb"], sc.transform(Xp[msel]), ym)
                            Pc = np.sort(proba(mm, Xsub[cand], 200_000), 1)
                            pick = cand[np.argsort(Pc[:, -1] - Pc[:, -2], kind="stable")[:take]]
                        msel += [int(s) for s in sub[pick]]
                    anchors["MARGIN"] = np.array(msel[:B]); sel_secs["MARGIN"] = round(time.time() - t, 1)

                for s, sfx in todoB:
                    meth = s + sfx
                    L = np.asarray(anchors[s]); ya = yp[L]
                    if sfx == "-PLAIN":  # A8 item 3a: backbone on the B selected flows only
                        for mn, mk in models(seed).items():
                            if (split, seed, B, meth, mn) in done:
                                continue
                            t2 = time.time()
                            m, note = fit(mk, sc.transform(Xp[L]), ya)
                            P = proba(m, Xte, 200_000)
                            row = dict(base(B, meth, mn), n_train=len(ya), n_classes_train=len(np.unique(ya)),
                                       sel_secs=sel_secs[s], fit_secs=round(time.time() - t2, 1),
                                       secs=round(sel_secs[s] + time.time() - t2, 1), peak_rss_gb=round(peak_gb(), 2),
                                       gpu_peak_gb=gpu_peak(), stage_secs=json.dumps(st),
                                       note="; ".join(x for x in (note, extra.get(s, "")) if x), **score(P, yte, sm, S))
                            write(row)
                            log(split, meth, B, mn, "seed", seed, "macroF1", round(row["f1"], 4), "secs", row["secs"])
                        continue
                    La = torch.from_numpy(L).to(dev)
                    ra = r_pool[La]
                    t = time.time()
                    cov, prop, plab, pw = propagate(Z, Z[La], ra, ya, K)
                    cov_pool = float(cov.float().mean())
                    cov_cert = cert_curve[B - 1] if s == "FLOWSEED" else float("nan")
                    prop_np = prop.cpu().numpy(); plab_np = plab.cpu().numpy(); pw_np = pw.float().cpu().numpy()
                    prng = np.random.default_rng(seed + 1100 + B)
                    idx_ps = []
                    pl_classes = np.unique(plab_np[prop_np])
                    cap = cfg["pseudo_cap"] // max(1, len(pl_classes))
                    for c in pl_classes:
                        ii = np.flatnonzero(prop_np & (plab_np == c))
                        ii = ii[~np.isin(ii, L)]
                        if len(ii) == 0:
                            continue
                        pr = np.clip(pw_np[ii], 0.05, 1.0); pr = pr / pr.sum()
                        idx_ps.append(prng.choice(ii, min(cap, len(ii)), replace=False, p=pr))
                    idx_ps = np.concatenate(idx_ps) if idx_ps else np.zeros(0, int)
                    Xa = np.vstack([sc.transform(Xp[L]), sc.transform(Xp[idx_ps])])
                    ya_all = np.concatenate([ya, plab_np[idx_ps]])
                    prop_secs = round(time.time() - t, 1)
                    tcov, tprop, tlab, _ = propagate(Zt, Z[La], ra, ya, K)
                    tprop_np, tlab_np = tprop.cpu().numpy(), tlab.cpu().numpy()
                    evt = torch.from_numpy(ev).to(dev)
                    ecov, eprop, elab, _ = propagate(Z[evt], Z[La], ra, ya, K)
                    ecov, eprop, elab = ecov.cpu().numpy(), eprop.cpu().numpy(), elab.cpu().numpy()
                    for mn, mk in models(seed).items():
                        if (split, seed, B, meth, mn) in done:
                            continue
                        t2 = time.time()
                        m, note = fit(mk, Xa, ya_all)
                        P = proba(m, Xte, 200_000)
                        oh = np.zeros_like(P); oh[np.flatnonzero(tprop_np), tlab_np[tprop_np]] = 1
                        P = np.where(tprop_np[:, None], 0.5 * oh + 0.5 * P, P)
                        ge = proba(m, sc.transform(Xp[ev]), 200_000).argmax(1)
                        hpred = np.where(eprop, elab, ge)
                        err_S = float((hpred != yp[ev]).mean())
                        ab = ~eprop
                        eg = float((ge[ab] != yp[ev][ab]).mean()) if ab.any() else 0.0
                        covS = float(ecov.mean())
                        bound1 = eps_S + (1 - covS + eps_S) * eg
                        row = dict(base(B, meth, mn), n_train=len(ya_all), n_classes_train=len(np.unique(ya_all)),
                                   cov_pool=round(cov_pool, 5),
                                   cov_cert=cov_cert if s != "FLOWSEED" else round(cov_cert, 5),
                                   test_covered=round(float(tcov.float().mean()), 5),
                                   test_propagated=round(float(tprop_np.mean()), 5),
                                   test_prop_acc=round(float((tlab_np[tprop_np] == yte[tprop_np]).mean()), 5) if tprop_np.any() else "",
                                   eps_S=round(eps_S, 5), err_S=round(err_S, 5), eg_S=round(eg, 5), bound1_S=round(bound1, 5),
                                   thm1_ok=bool(err_S <= bound1 + 1e-9),
                                   thm3_ok=(bool(cov_cert <= cov_pool + 1e-9) if s == "FLOWSEED" else ""),
                                   sel_secs=sel_secs[s], fit_secs=round(time.time() - t2, 1),
                                   secs=round(sel_secs[s] + prop_secs + time.time() - t2, 1), peak_rss_gb=round(peak_gb(), 2),
                                   gpu_peak_gb=gpu_peak(), stage_secs=json.dumps(st),
                                   note="; ".join(x for x in (note, extra.get(s, "")) if x), **score(P, yte, sm, S))
                        write(row)
                        log(split, meth, B, mn, "seed", seed, "macroF1", round(row["f1"], 4), "cov", round(cov_pool, 3),
                            "thm1", row["thm1_ok"], "thm3", row["thm3_ok"], "secs", row["secs"])
            del Z, Zt, C, Acl, Dcl, r_pool, Zs, enc
            if dev == "cuda":
                torch.cuda.empty_cache()
            log(split, "seed", seed, "total secs", round(time.time() - ts, 1))
        del Xq

    # A8 items 3-4: per-family chronological split (A6)
    plans = []
    for seed in sorted(set(curve) | set(plain)):
        p_ = dict(oracle=False, learners=[], learn_B=[], full_B=[], full_rules=[], plain_B=[50, 100], plain_rules=ALL_RULES)
        if seed in curve:
            p_.update(learners=["TGT", "SSL", "LS", "TFM"], learn_B=[20, 200, 500], full_B=[20, 200, 500],
                      full_rules=ALL_RULES, plain_B=[20, 50, 100, 200, 500])
        plans.append((seed, p_))
    if pcfix:  # A9: ProbCover rows only, K=B per budget
        plans = [(s_, dict(oracle=False, learners=[], learn_B=[], full_B=[20, 50, 200] if s_ in pcc else [50],
                           full_rules=["PROBCOVER"], plain_B=[20, 50, 100, 200] if s_ in pcc else [50],
                           plain_rules=["PROBCOVER"])) for s_ in sorted(set(pcc) | set(pcb))]
    if plans:
        run_split("a6", Xp, yp, Xt, yt, plans)
    # A8 item 5: random 60/40 split of the A6 pool and test flows together
    if iid:
        Xall = np.concatenate([Xp, Xt]); yall = np.concatenate([yp, yt])
        del Xp, Xt
        perm0 = np.random.default_rng(4242).permutation(len(yall))
        cut = int(0.6 * len(yall))
        pi, ti = np.sort(perm0[:cut]), np.sort(perm0[cut:])
        del perm0
        Xp, yp, Xt, yt = Xall[pi], yall[pi], Xall[ti], yall[ti]
        del Xall, yall, pi, ti
        plans = [(seed, dict(oracle=True, learners=["TGT"], learn_B=[50, 100], full_B=[50, 100],
                             full_rules=["TYPICLUST", "FLOWSEED"], plain_B=[50, 100], plain_rules=["RANDOM"]))
                 for seed in iid]
        run_split("iid", Xp, yp, Xt, yt, plans)
    log("DONE total secs", round(time.time() - t0, 1))
    (out / f"{PFX}_DONE.txt").write_text(f"done {time.ctime()}\n")


if __name__ == "__main__":
    main()
