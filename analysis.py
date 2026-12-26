"""Kayitli protokole (PROTOKOL.md) gore istatistiksel analiz. Yalnizca numpy ve pandas kullanir.
Girdi: results/*.json  Cikti: results/analysis/*.csv"""
import json, glob, os, itertools
import numpy as np, pandas as pd

IN = "results"; OUT = os.path.join(IN, "analysis"); os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261222)
METHODS = ["IQL", "VDN", "QMIX"]
PAIRS = [("VDN", "IQL"), ("QMIX", "IQL"), ("QMIX", "VDN")]
DELTA = 0.25; NBOOT = 10_000; NPERM = 100_000; COLLAPSE = 0.1
METRICS = ["ret", "success_ep", "coord_ep", "solo_ep", "failed_ep", "attempt_ep", "coord_rate", "imbalance",
           "move_frac", "wait_frac", "approach_frac", "move_asym", "approach_asym", "min_share", "completed"]


# ----------------------------------------------------------------------------- veri
def load():
    rows, curves = [], []
    for f in sorted(glob.glob(os.path.join(IN, "E[1-5]_*.json"))):
        r = json.load(open(f))
        S = len(r["seeds"])
        for i in range(S):
            row = dict(exp=r["exp"], method=r["method"], rs=round(r["rs"][i], 4), seed=r["seeds"][i],
                       steps=r["steps"], lr=r["lr"], view=r["view"] if r["view"] is not None else 0,
                       iql_sum=r["iql_sum"])
            for k in METRICS:
                row[k] = r["final"][k][i]
            rows.append(row)
            for c in r["curve"]:
                curves.append(dict(exp=r["exp"], method=r["method"], rs=round(r["rs"][i], 4), seed=r["seeds"][i],
                                   steps=r["steps"], lr=r["lr"], view=row["view"], iql_sum=r["iql_sum"],
                                   step=c["step"], ret=c["ret"][i], success=c["success"][i], coord=c["coord"][i]))
    df = pd.DataFrame(rows).replace({None: np.nan})
    df[METRICS] = df[METRICS].astype(float)
    return df, pd.DataFrame(curves)


# ----------------------------------------------------------------------------- istatistik araclari
def boot_ci(x, n=NBOOT, level=0.95, stat=np.mean):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(len(x), size=(n, len(x)))
    b = stat(x[idx], axis=1)
    a = (1 - level) / 2
    return tuple(np.quantile(b, [a, 1 - a]))


def boot_diff(x, y, n=NBOOT, level=0.95):
    x, y = np.asarray(x, float), np.asarray(y, float)
    bx = x[RNG.integers(len(x), size=(n, len(x)))].mean(1)
    by = y[RNG.integers(len(y), size=(n, len(y)))].mean(1)
    a = (1 - level) / 2
    return tuple(np.quantile(bx - by, [a, 1 - a]))


def perm_test(x, y, n=NPERM):
    """Iki yonlu Monte Carlo permutasyon testi (ortalama farki); p = (b+1)/(n+1)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.concatenate([x, y]); nx = len(x); obs = x.mean() - y.mean()
    cnt = 0; done = 0
    while done < n:
        m = min(20_000, n - done)
        P = np.argsort(RNG.random((m, len(z))), 1)
        zz = z[P]
        d = zz[:, :nx].mean(1) - zz[:, nx:].mean(1)
        cnt += int((np.abs(d) >= abs(obs) - 1e-12).sum()); done += m
    return (cnt + 1) / (n + 1)


def signflip_test(x, y, n=NPERM):
    d = np.asarray(x, float) - np.asarray(y, float); obs = d.mean()
    s = RNG.choice([-1.0, 1.0], size=(n, len(d)))
    return ((np.abs((s * d).mean(1)) >= abs(obs) - 1e-12).sum() + 1) / (n + 1)


def hedges_g(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return 0.0 if x.mean() == y.mean() else np.sign(x.mean() - y.mean()) * np.inf
    J = 1 - 3 / (4 * (nx + ny) - 9)
    return J * (x.mean() - y.mean()) / sp


def g_ci(x, y, n=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    gs = []
    for _ in range(n):
        gs.append(hedges_g(x[RNG.integers(len(x), size=len(x))], y[RNG.integers(len(y), size=len(y))]))
    gs = np.array(gs); gs = gs[np.isfinite(gs)]
    return tuple(np.quantile(gs, [0.025, 0.975])) if len(gs) else (np.nan, np.nan)


def spearman(x, y):
    rx = pd.Series(x).rank().values; ry = pd.Series(y).rank().values
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def logistic_fit(x, y, iters=100):
    """y ~ sigmoid(b0 + b1 x), Newton-Raphson (kucuk ridge ile)."""
    X = np.c_[np.ones_like(x), x]; b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        lam = np.array([0.0, 1e-2])                      # tam ayrisma durumunda sonlu cozum icin kucuk ridge
        H = X.T @ (X * W[:, None]) + np.diag(lam) + 1e-9 * np.eye(2); g = X.T @ (y - p) - lam * b
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


# ----------------------------------------------------------------------------- ozet tablolari
def describe(df, keys):
    out = []
    for kv, g in df.groupby(keys):
        row = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
        row["n"] = len(g)
        for m in METRICS:
            x = g[m].values.astype(float); xv = x[~np.isnan(x)]
            row[m + "_k"] = len(xv)
            row[m + "_mean"] = xv.mean() if len(xv) else np.nan
            row[m + "_sd"] = xv.std(ddof=1) if len(xv) > 1 else np.nan
            row[m + "_median"] = np.median(xv) if len(xv) else np.nan
            lo, hi = boot_ci(xv, n=NBOOT if m == "ret" else 2000)
            row[m + "_lo"], row[m + "_hi"] = lo, hi
        k = int((g["success_ep"] < COLLAPSE).sum())
        row["collapse_k"] = k; row["collapse_lo"], row["collapse_hi"] = wilson(k, len(g))
        out.append(row)
    return pd.DataFrame(out)


def compare(df, groups, family, a_col="method", pairs=PAIRS, metric="ret"):
    out = []
    for gv, g in df.groupby(groups):
        for a, b in pairs:
            ga = g[g[a_col] == a].sort_values("seed"); gb = g[g[a_col] == b].sort_values("seed")
            if len(ga) == 0 or len(gb) == 0:
                continue
            x, y = ga[metric].values, gb[metric].values
            d = x.mean() - y.mean()
            lo, hi = boot_diff(x, y)
            lo90, hi90 = boot_diff(x, y, level=0.90)
            row = dict(zip(groups, gv if isinstance(gv, tuple) else (gv,)))
            paired = len(x) == len(y) and (ga.seed.values == gb.seed.values).all()
            row.update(family=family, A=a, B=b, nA=len(x), nB=len(y), meanA=x.mean(), meanB=y.mean(), diff=d,
                       lo=lo, hi=hi, lo90=lo90, hi90=hi90, p_perm=perm_test(x, y), g=hedges_g(x, y))
            row["g_lo"], row["g_hi"] = g_ci(x, y)
            row["equiv"] = bool(lo90 > -DELTA and hi90 < DELTA)
            row["p_signflip"] = signflip_test(x, y) if paired else np.nan
            row["spearman"] = spearman(x, y) if paired else np.nan
            out.append(row)
    res = pd.DataFrame(out)
    if len(res):
        res["p_holm"] = holm(res["p_perm"].values)
        res["sig"] = res["p_holm"] < 0.05
    return res


def curve_summary(cv, keys):
    out = []
    for kv, g in cv.groupby(keys + ["step"]):
        x = g["ret"].values
        lo, hi = boot_ci(x, n=1000)
        out.append(dict(zip(keys + ["step"], kv), mean=x.mean(), lo=lo, hi=hi, n=len(x)))
    return pd.DataFrame(out)


def slope_last(cv, keys, last=50_000):
    """Son 50 bin adimdaki egim (kosu basina dogrusal egim, 100 bin adim basina getiri)."""
    out = []
    for kv, g in cv.groupby(keys):
        smax = g.step.max(); h = g[g.step > smax - last - 1]
        sl = []
        for s, gs in h.groupby("seed"):
            sl.append(np.polyfit(gs.step.values / 1e5, gs.ret.values, 1)[0])
        sl = np.array(sl); lo, hi = boot_ci(sl, n=2000)
        out.append(dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)), slope=sl.mean(), slope_lo=lo, slope_hi=hi))
    return pd.DataFrame(out)


if __name__ == "__main__":
    df, cv = load()
    df.to_csv(os.path.join(OUT, "runs_final.csv"), index=False)
    e1 = df[df.exp == "E1"]
    desc1 = describe(e1, ["method", "rs"]); desc1.to_csv(os.path.join(OUT, "E1_describe.csv"), index=False)
    cmp1 = compare(e1, ["rs"], "F1"); cmp1.to_csv(os.path.join(OUT, "E1_compare.csv"), index=False)
    # ikincil olcutler (kesifsel, Holm her olcut icinde)
    sec = []
    for m in ["coord_ep", "solo_ep", "success_ep", "failed_ep", "move_frac", "wait_frac", "approach_frac"]:
        c = compare(e1, ["rs"], "S_" + m, metric=m); c["metric"] = m; sec.append(c)
    pd.concat(sec).to_csv(os.path.join(OUT, "E1_compare_secondary.csv"), index=False)
    # cokus esigi
    thr = []
    for m in METHODS:
        g = e1[e1.method == m]; x = g.rs.values; y = (g.success_ep.values < COLLAPSE).astype(float)
        b = logistic_fit(x, y); t = -b[0] / b[1] if b[1] != 0 else np.nan
        bs = []
        for _ in range(1000):
            idx = np.concatenate([RNG.choice(np.where(x == r)[0], size=(x == r).sum()) for r in np.unique(x)])
            bb = logistic_fit(x[idx], y[idx]); bs.append(-bb[0] / bb[1] if bb[1] != 0 else np.nan)
        bs = np.array(bs); bs = bs[np.isfinite(bs)]
        pr = g.groupby("rs").apply(lambda h: (h.success_ep < COLLAPSE).mean())
        above = pr[pr >= 0.5].index.max() if (pr >= 0.5).any() else np.nan     # cokusun >=%50 oldugu en buyuk r_s
        below = pr[(pr < 0.5) & (pr.index > (above if np.isfinite(above) else -9))].index.min()
        thr.append(dict(method=m, b0=b[0], b1=b[1], rs50=t, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                        emp_max_collapsed=above, emp_min_ok=below))
    pd.DataFrame(thr).to_csv(os.path.join(OUT, "E1_collapse_threshold.csv"), index=False)
    # E2 uzatilmis egitim (200k sonuclari E1'den)
    e2x = df[df.exp == "E2"]
    e2 = pd.concat([e2x, e1[e1.rs.isin(e2x.rs.unique())]])
    describe(e2, ["method", "rs", "steps"]).to_csv(os.path.join(OUT, "E2_describe.csv"), index=False)
    compare(e2x, ["rs", "steps"], "F2").to_csv(os.path.join(OUT, "E2_compare.csv"), index=False)
    b5 = compare(e2[e2.steps.isin([200_000, 500_000])], ["method", "rs"], "E2_budget", a_col="steps", pairs=[(500_000, 200_000)])
    b1 = compare(e2[(e2.rs == 0.0)], ["method", "rs"], "E2_budget1M", a_col="steps", pairs=[(1_000_000, 200_000), (1_000_000, 500_000)])
    pd.concat([b5, b1]).to_csv(os.path.join(OUT, "E2_budget.csv"), index=False)
    thr5 = []
    g5 = e2x[e2x.steps == 500_000]
    for m in METHODS:
        g = g5[g5.method == m]; pr = g.groupby("rs").apply(lambda h: (h.success_ep < COLLAPSE).mean())
        thr5.append(dict(method=m, **{f"collapse_{r}": v for r, v in pr.items()}))
    pd.DataFrame(thr5).to_csv(os.path.join(OUT, "E2_collapse.csv"), index=False)
    # E3 kisitli gozlem
    e3 = df[df.exp == "E3"]
    describe(e3, ["method", "rs"]).to_csv(os.path.join(OUT, "E3_describe.csv"), index=False)
    compare(e3, ["rs"], "F3").to_csv(os.path.join(OUT, "E3_compare.csv"), index=False)
    e34 = pd.concat([e3, e1[e1.rs.isin([1.0, 0.25, 0.0])]])
    compare(e34, ["method", "rs"], "F4", a_col="view", pairs=[(2, 0)]).to_csv(os.path.join(OUT, "E3_vs_full.csv"), index=False)
    # E4 / E5 tanimlayici
    e4 = pd.concat([df[df.exp == "E4"], e1[e1.rs.isin([1.0, 0.25, 0.0]) & e1.seed.isin(range(1000, 1010))]])
    describe(e4, ["method", "rs", "lr"]).to_csv(os.path.join(OUT, "E4_describe.csv"), index=False)
    e5 = pd.concat([df[df.exp == "E5"], e1[e1.rs.isin([1.0, 0.25, 0.0]) & (e1.method == "IQL")]])
    describe(e5, ["rs", "iql_sum"]).to_csv(os.path.join(OUT, "E5_describe.csv"), index=False)
    compare(e5, ["rs"], "E5", a_col="iql_sum", pairs=[(True, False)]).to_csv(os.path.join(OUT, "E5_compare.csv"), index=False)
    # ogrenme egrileri
    c1 = curve_summary(cv[cv.exp == "E1"], ["method", "rs"]); c1.to_csv(os.path.join(OUT, "E1_curves.csv"), index=False)
    c2 = curve_summary(cv[cv.exp == "E2"], ["method", "rs", "steps"]); c2.to_csv(os.path.join(OUT, "E2_curves.csv"), index=False)
    slope_last(cv[cv.exp == "E1"], ["method", "rs"]).to_csv(os.path.join(OUT, "E1_slopes.csv"), index=False)
    slope_last(cv[cv.exp == "E2"], ["method", "rs", "steps"]).to_csv(os.path.join(OUT, "E2_slopes.csv"), index=False)
    print("analiz bitti")
