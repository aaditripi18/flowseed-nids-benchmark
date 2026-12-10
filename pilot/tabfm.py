"""Amendment A3 (GATES.md): TabPFN v2 and TabICL on the pilot's exact 100-label splits.
Usage: python tabfm.py [--smoke]   (smoke = seed 0, 17to18, first 2k subset rows, timing only)"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, ".pydeps"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".pydeps", "hf"))
os.environ["TABPFN_NO_BROWSER"] = "1"
sys.argv_smoke = "--smoke" in sys.argv
_argv = sys.argv; sys.argv = [sys.argv[0]]  # run.py reads --smoke; keep full-size sampling
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.semi_supervised import SelfTrainingClassifier
import run as R  # same load(), sample(), N_PER_CLASS, seeds
sys.argv = _argv
from huggingface_hub import hf_hub_download
from tabpfn import TabPFNClassifier
from tabicl import TabICLClassifier

SMOKE = sys.argv_smoke
PFN_CKPT = hf_hub_download("Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier-v2_default.ckpt")

def splits(src, tgt, seed):
    """Exactly the draws of run.run_direction, in the same rng order."""
    Xt, yt = R.sample(tgt, seed + 100)
    rng = np.random.default_rng(seed); idx = rng.permutation(len(yt)); h = len(yt) // 2
    tr, te = idx[:h], idx[h:]
    Xt_tr, yt_tr, Xt_te, yt_te = Xt[tr], yt[tr], Xt[te], yt[te]
    _few = rng.choice(len(yt_tr), size=max(10, len(yt_tr) // 100), replace=False)
    pos = np.flatnonzero(yt_tr == 1); neg = np.flatnonzero(yt_tr == 0)
    k100 = np.concatenate([rng.choice(pos, 50, replace=False), rng.choice(neg, 50, replace=False)])
    sc = StandardScaler().fit(Xt_tr)
    unl = rng.choice(np.setdiff1d(np.arange(len(yt_tr)), k100), size=min(20_000, len(yt_tr) - 100), replace=False)
    sub = np.random.default_rng(seed + 500).choice(len(yt_te), size=min(20_000, len(yt_te)), replace=False)  # A3b
    return dict(k=(sc.transform(Xt_tr[k100]), yt_tr[k100]), full=(sc.transform(Xt_tr), yt_tr),
                unl=sc.transform(Xt_tr[unl]), te=(sc.transform(Xt_te[sub]), yt_te[sub]))

def models(seed):
    return {
        "TABPFN100": lambda: TabPFNClassifier(model_path=PFN_CKPT, device="cpu", random_state=seed),
        "TABICL100": lambda: TabICLClassifier(checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
                                              device="cpu", random_state=seed),
    }

def predict(m, X, bs=2_000):
    return np.concatenate([m.predict_proba(X[i:i + bs])[:, 1] for i in range(0, len(X), bs)])

def main():
    d17, d18 = R.load("d17"), R.load("d18")
    dirs = {"17to18": (d17, d18), "18to17": (d18, d17)}
    seeds = [0] if SMOKE else R.SEEDS
    out = []
    for seed in seeds:
        for name, (a, b) in dirs.items():
            if SMOKE and name != "17to18": continue
            S = splits(a, b, seed); (Xk, yk), (Xf, yf), Xu, (Xb, yb) = S["k"], S["full"], S["unl"], S["te"]
            if SMOKE: Xb, yb = Xb[:2000], yb[:2000]
            jobs = [(meth, mk, "plain") for meth, mk in models(seed).items()]
            for mname, mk in R.models(seed).items():
                jobs += [("ORACLE", mk, "oracle"), ("TGT100", mk, "plain"), ("SSL100", mk, "ssl")]
                jobs[-3:] = [(j[0], j[1], j[2], mname) for j in jobs[-3:]]
            for job in jobs:
                meth, mk, kind = job[:3]; mname = job[3] if len(job) > 3 else meth.lower()[:6]
                t0 = time.time()
                if kind == "oracle": m = mk().fit(Xf, yf)
                elif kind == "ssl":
                    m = SelfTrainingClassifier(mk(), threshold=0.95, max_iter=10).fit(
                        np.vstack([Xk, Xu]), np.concatenate([yk, -np.ones(len(Xu), int)]))
                else: m = mk().fit(Xk, yk)
                p = predict(m, Xb)
                f1 = f1_score(yb, (p >= 0.5).astype(int), average="macro"); auc = roc_auc_score(yb, p)
                out.append(dict(seed=seed, direction=name, method=meth, model=mname, f1=f1, auc=auc,
                                n_test=len(yb), secs=round(time.time() - t0, 1)))
                print(out[-1], flush=True)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(HERE, "results_tabfm_smoke.csv" if SMOKE else "results_tabfm.csv"), index=False)
    print(df.groupby(["direction", "method", "model"])[["f1", "auc"]].mean().round(4).to_string())
    print("EXIT 0")

if __name__ == "__main__":
    main()
