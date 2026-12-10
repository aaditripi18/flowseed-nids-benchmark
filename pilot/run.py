"""Pilot per GATES.md. Usage: python run.py [--smoke]"""
import sys, json, time
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.semi_supervised import SelfTrainingClassifier

HERE = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv
N_PER_CLASS = 5_000 if SMOKE else 150_000
SEEDS = [0] if SMOKE else [0, 1, 2]

def load(tag):
    d = pd.read_pickle(HERE / "cache" / f"{tag}.pkl")
    d = d.drop(columns=[c for c in d.columns if "Dst_Port" in c])  # identifier-like shortcut
    return d

def sample(d, seed):
    rng = np.random.default_rng(seed)
    ben = d[d.family == "benign"]; att = d[d.family != "benign"]
    ben = ben.sample(min(len(ben), N_PER_CLASS), random_state=seed)
    # stratify attacks: equal share per family, topped up from larger families
    fams = att.family.unique(); per = N_PER_CLASS // len(fams); parts = []
    for f in fams:
        g = att[att.family == f]; parts.append(g.sample(min(len(g), per), random_state=seed))
    att_s = pd.concat(parts)
    rest = att.drop(att_s.index)
    need = N_PER_CLASS - len(att_s)
    if need > 0 and len(rest): att_s = pd.concat([att_s, rest.sample(min(need, len(rest)), random_state=seed)])
    s = pd.concat([ben, att_s]).sample(frac=1, random_state=seed)
    X = s.drop(columns=["family"]).to_numpy(np.float64)
    X = np.sign(X) * np.log1p(np.abs(X))
    y = (s.family != "benign").to_numpy(int)
    return X, y

def coral(Xs, Xt, eps=1.0):
    cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1])
    ct = np.cov(Xt, rowvar=False) + eps * np.eye(Xt.shape[1])
    def msqrt(c, inv=False):
        w, v = np.linalg.eigh(c); w = np.clip(w, 1e-8, None)
        return (v * (w ** (-0.5 if inv else 0.5))) @ v.T
    return Xs @ msqrt(cs, inv=True) @ msqrt(ct)

def models(seed):
    return {
        "hgb": lambda: HistGradientBoostingClassifier(max_iter=300, random_state=seed),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=40, early_stopping=True,
                                     random_state=seed, batch_size=512),
    }

def score(m, X, y):
    p = m.predict_proba(X)[:, 1]
    return f1_score(y, (p >= 0.5).astype(int), average="macro"), roc_auc_score(y, p)

def run_direction(src, tgt, seed, out):
    Xs, ys = sample(src, seed); Xt, yt = sample(tgt, seed + 100)
    rng = np.random.default_rng(seed); idx = rng.permutation(len(yt)); h = len(yt) // 2
    tr, te = idx[:h], idx[h:]
    Xt_tr, yt_tr, Xt_te, yt_te = Xt[tr], yt[tr], Xt[te], yt[te]
    sc_s = StandardScaler().fit(Xs); sc_t = StandardScaler().fit(Xt_tr)
    q_s = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000, random_state=seed).fit(Xs)
    q_t = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000, random_state=seed).fit(Xt_tr)
    few = rng.choice(len(yt_tr), size=max(10, len(yt_tr) // 100), replace=False)
    pos = np.flatnonzero(yt_tr == 1); neg = np.flatnonzero(yt_tr == 0)
    k100 = np.concatenate([rng.choice(pos, 50, replace=False), rng.choice(neg, 50, replace=False)])
    sc_100 = StandardScaler().fit(Xt_tr)  # unlabelled target statistics are allowed
    views = {
        "SRC":    (sc_s.transform(Xs), ys, sc_s.transform(Xt_te)),
        "PDN":    (sc_s.transform(Xs), ys, sc_t.transform(Xt_te)),
        "PDQ":    (q_s.transform(Xs), ys, q_t.transform(Xt_te)),
        "CORAL":  (coral(sc_s.transform(Xs), sc_t.transform(Xt_tr)), ys, sc_t.transform(Xt_te)),
        "ORACLE": (sc_t.transform(Xt_tr), yt_tr, sc_t.transform(Xt_te)),
        "FEW1":   (np.vstack([sc_s.transform(Xs), sc_s.transform(Xt_tr[few])]),
                   np.concatenate([ys, yt_tr[few]]), sc_s.transform(Xt_te)),
        "TGT1":   (sc_t.transform(Xt_tr[few]), yt_tr[few], sc_t.transform(Xt_te)),
        "TGT100": (sc_100.transform(Xt_tr[k100]), yt_tr[k100], sc_100.transform(Xt_te)),
        "SSL100": "ssl",
        "FEW100": (np.vstack([sc_s.transform(Xs), sc_s.transform(Xt_tr[k100])]),
                   np.concatenate([ys, yt_tr[k100]]), sc_s.transform(Xt_te)),
    }
    unl = rng.choice(np.setdiff1d(np.arange(len(yt_tr)), k100), size=min(20_000, len(yt_tr) - 100), replace=False)
    for meth, v in views.items():
        for mname, mk in models(seed).items():
            t0 = time.time()
            if v == "ssl":
                Xa = sc_100.transform(np.vstack([Xt_tr[k100], Xt_tr[unl]]))
                ya = np.concatenate([yt_tr[k100], -np.ones(len(unl), int)]); Xb = sc_100.transform(Xt_te)
                m = SelfTrainingClassifier(mk(), threshold=0.95, max_iter=10).fit(Xa, ya)
            else:
                Xa, ya, Xb = v; m = mk().fit(Xa, ya)
            f1, auc = score(m, Xb, yt_te)
            out.append(dict(seed=seed, method=meth, model=mname, f1=f1, auc=auc, secs=round(time.time() - t0, 1)))
            print(out[-1], flush=True)

def main():
    d17, d18 = load("d17"), load("d18")
    res = []
    for seed in SEEDS:
        for name, (a, b) in {"17to18": (d17, d18), "18to17": (d18, d17)}.items():
            r = []; run_direction(a, b, seed, r)
            for x in r: x["direction"] = name
            res += r
    df = pd.DataFrame(res)
    df.to_csv(HERE / ("results_smoke.csv" if SMOKE else "results.csv"), index=False)
    agg = df.groupby(["direction", "method", "model"])[["f1", "auc"]].mean().round(4)
    print(agg.to_string())

if __name__ == "__main__":
    main()
