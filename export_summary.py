"""Analiz ciktilarindan sekil ve tablo icin kompakt ozet paketi uretir (results/analysis/summary_pack.json ve data/)."""
import json, os, gzip, base64
import numpy as np, pandas as pd
A = "results/analysis"; R = "results"
P = {}
def put(name, df, cols=None, nd=4):
    if cols: df = df[[c for c in cols if c in df.columns]]
    P[name] = df.round(nd).to_csv(index=False)
base = ["n"]; mets = ["ret", "success_ep", "coord_ep", "solo_ep", "failed_ep", "attempt_ep", "coord_rate", "imbalance",
                      "move_frac", "wait_frac", "approach_frac", "move_asym", "approach_asym", "min_share"]
dcols = lambda keys: keys + base + ["ret_sd", "ret_median"] + [f"{m}_{s}" for m in mets for s in ["mean", "lo", "hi", "k"]] + ["collapse_k", "collapse_lo", "collapse_hi"]
put("e1d.csv", pd.read_csv(f"{A}/E1_describe.csv"), dcols(["method", "rs"]))
put("e2d.csv", pd.read_csv(f"{A}/E2_describe.csv"), dcols(["method", "rs", "steps"]))
put("e3d.csv", pd.read_csv(f"{A}/E3_describe.csv"), dcols(["method", "rs"]))
put("e4d.csv", pd.read_csv(f"{A}/E4_describe.csv"), ["method", "rs", "lr", "n", "ret_mean", "ret_sd", "ret_lo", "ret_hi", "success_ep_mean", "collapse_k"])
put("e5d.csv", pd.read_csv(f"{A}/E5_describe.csv"), ["rs", "iql_sum", "n", "ret_mean", "ret_sd", "ret_lo", "ret_hi", "success_ep_mean", "collapse_k"])
cc = ["rs", "steps", "method", "iql_sum", "family", "A", "B", "nA", "nB", "meanA", "meanB", "diff", "lo", "hi", "lo90", "hi90", "p_perm", "p_holm", "sig", "g", "g_lo", "g_hi", "equiv", "p_signflip", "spearman", "metric"]
for f, n in [("E1_compare", "e1cmp.csv"), ("E2_compare", "e2cmp.csv"), ("E2_budget", "e2bud.csv"), ("E3_compare", "e3cmp.csv"),
             ("E3_vs_full", "e3full.csv"), ("E5_compare", "e5cmp.csv"), ("E1_compare_secondary", "e1sec.csv")]:
    put(n, pd.read_csv(f"{A}/{f}.csv"), cc if n != "e1sec.csv" else ["metric", "rs", "A", "B", "diff", "p_holm", "sig"], nd=4)
put("thr.csv", pd.read_csv(f"{A}/E1_collapse_threshold.csv"))
put("e1slope.csv", pd.read_csv(f"{A}/E1_slopes.csv")); put("e2slope.csv", pd.read_csv(f"{A}/E2_slopes.csv"))
runs = pd.read_csv(f"{A}/runs_final.csv")
put("e1r.csv", runs[runs.exp == "E1"], ["method", "rs", "seed", "ret"], nd=3)
c1 = pd.read_csv(f"{A}/E1_curves.csv")
put("e1c.csv", c1[c1.rs.isin([1.0, 0.25, 0.0, -0.125])], ["method", "rs", "step", "mean", "lo", "hi"], nd=3)
c2 = pd.read_csv(f"{A}/E2_curves.csv")
put("e2c.csv", c2[(c2.steps == 1_000_000) & (c2.rs == 0.0)], ["method", "steps", "step", "mean", "lo", "hi"], nd=3)
put("e2col.csv", pd.read_csv(f"{A}/E2_collapse.csv"))
h = json.load(open(f"{R}/E7_heuristic.json"))
put("heur.csv", pd.DataFrame([dict(rs=float(k), coord_ret=np.mean(v["coord"]["ret"]), solo_ret=np.mean(v["solo"]["ret"]),
                                   coord_succ=np.mean(v["coord"]["success_ep"]), solo_succ=np.mean(v["solo"]["success_ep"]),
                                   coord_ret_sd=np.std(v["coord"]["ret"], ddof=1)) for k, v in h.items()]))
import glob
rows = []
for f in sorted(glob.glob(f"{R}/E6_*.json")):
    v = json.load(open(f)); g, m = v["game"], v["method"]
    if True:
        from collections import Counter
        cnt = Counter(tuple(x) for x in v["joint"])
        rows.append(dict(game=g, method=m, joint=";".join(f"{'abc'[a]}{'abc'[b]}:{c}" for (a, b), c in sorted(cnt.items())),
                         mean_payoff=float(np.mean(v["payoff"]))))
put("matrix.csv", pd.DataFrame(rows))
s = json.dumps(P)
json.dump(P, open(f"{A}/summary_pack.json", "w"))
os.makedirs("data", exist_ok=True)
for k, v in P.items():
    open(os.path.join("data", k), "w").write(v)
b = base64.b64encode(gzip.compress(s.encode(), 9)).decode()
open(f"{A}/summary_pack.b64", "w").write(b)
print(len(s), len(b))
