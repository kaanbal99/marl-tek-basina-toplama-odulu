"""Makale tablolarini (Markdown) data/ altindaki analiz ozetlerinden uretir: tables/*.md"""
import os, sys
import pandas as pd, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "data"
O = sys.argv[2] if len(sys.argv) > 2 else "tables"
os.makedirs(O, exist_ok=True)
M = ["IQL", "VDN", "QMIX"]


def f(x, n=2):
    if pd.isna(x):
        return "N/A"
    s = f"{x:.{n}f}".replace(".", ",")
    if s.startswith("-"):
        s = "−" + s[1:]
    if s in ("−0,00", "−0,000"):
        s = s[1:]
    return s


def rsf(r):
    return ("%g" % r).replace(".", ",").replace("-", "−")


def p(x):
    return "<0,001" if x < 0.001 else f(x, 3)


def w(name, lines):
    open(os.path.join(O, name + ".md"), "w").write("\n".join(lines) + "\n")


d = pd.read_csv(f"{D}/e1d.csv")
L = ["| r_s | IQL | VDN | QMIX | Çöken koşu (IQL/VDN/QMIX) |", "|---|---|---|---|---|"]
for r in sorted(d.rs.unique(), reverse=True):
    g = d[d.rs == r].set_index("method")
    L.append(f"| {rsf(r)} | " + " | ".join(f"{f(g.loc[m, 'ret_mean'])} ± {f(g.loc[m, 'ret_sd'])} ({f(g.loc[m, 'ret_median'])})" for m in M)
             + " | " + "/".join(str(int(g.loc[m, "collapse_k"])) for m in M) + " |")
w("t_ret", L)

H = ["| r_s | Yöntem | Koordineli | Bireysel | Başarısız girişim | Koordinasyon oranı (k) | Katkı dengesizliği (k) | Hareket | Bekleme |",
     "|---|---|---|---|---|---|---|---|---|"]


def beh(rows):
    out = []
    for r in rows:
        for m in M:
            g = d[(d.rs == r) & (d.method == m)].iloc[0]
            out.append(f"| {rsf(r)} | {m} | {f(g.coord_ep_mean)} | {f(g.solo_ep_mean)} | {f(g.failed_ep_mean)} | "
                       f"{f(g.coord_rate_mean)} ({int(g.coord_rate_k)}) | {f(g.imbalance_mean)} ({int(g.imbalance_k)}) | "
                       f"{f(g.move_frac_mean)} | {f(g.wait_frac_mean)} |")
    return out


w("t_beh", H + beh([1.0, 0.75, 0.25, 0.0, -0.025, -0.125]))
w("t_beh_full", H + beh(sorted(d.rs.unique(), reverse=True)))

t = pd.read_csv(f"{D}/thr.csv")
L = ["| Yöntem | Lojistik %50 eşiği [%95 GA] | Çöküşün %50 ve üzeri olduğu en büyük r_s | Çöküşün %50 altına indiği ilk r_s |", "|---|---|---|---|"]
for _, g in t.iterrows():
    L.append(f"| {g.method} | {f(g.rs50, 3)} [{f(g.lo, 3)}; {f(g.hi, 3)}] | {rsf(g.emp_max_collapsed)} | {rsf(g.emp_min_ok)} |")
w("t_thr", L)

CH = ["| r_s | Karşılaştırma | Fark [%95 GA] | Hedges g [%95 GA] | p (ham) | p (Holm) | TOST eşdeğer |", "|---|---|---|---|---|---|---|"]


def cmp_rows(cc):
    out = []
    for _, g in cc.iterrows():
        out.append(f"| {rsf(g.rs)} | {g.A} − {g.B} | {f(g['diff'])} [{f(g.lo)}; {f(g.hi)}] | {f(g.g)} [{f(g.g_lo)}; {f(g.g_hi)}] | "
                   f"{p(g.p_perm)} | {p(g.p_holm)}{' *' if g.sig else ''} | {'evet' if g.equiv else 'hayır'} |")
    return out


c = pd.read_csv(f"{D}/e1cmp.csv")
w("t_cmp", CH + cmp_rows(c[c.p_perm < 0.05].sort_values("rs", ascending=False)))
w("t_cmp_full", CH + cmp_rows(c[c.rs > -0.1].sort_values("rs", ascending=False)))

e2 = pd.read_csv(f"{D}/e2d.csv")
L = ["| r_s | IQL 200 bin → 500 bin | VDN 200 bin → 500 bin | QMIX 200 bin → 500 bin | Çöken koşu, 500 bin (IQL/VDN/QMIX) |", "|---|---|---|---|---|"]
for r in sorted(e2[e2.steps == 500_000].rs.unique(), reverse=True):
    cells = []
    for m in M:
        a = e2[(e2.rs == r) & (e2.method == m) & (e2.steps == 200_000)].iloc[0]
        b = e2[(e2.rs == r) & (e2.method == m) & (e2.steps == 500_000)].iloc[0]
        cells.append(f"{f(a.ret_mean)} → {f(b.ret_mean)}")
    ck = "/".join(str(int(e2[(e2.rs == r) & (e2.method == m) & (e2.steps == 500_000)].iloc[0].collapse_k)) for m in M)
    L.append(f"| {rsf(r)} | " + " | ".join(cells) + f" | {ck} |")
g1 = e2[(e2.rs == 0) & (e2.steps == 1_000_000)].set_index("method")
L.append("| 0 (1 milyon adım) | " + " | ".join(f"{f(g1.loc[m, 'ret_mean'])}" for m in M) + " | " + "/".join(str(int(g1.loc[m, "collapse_k"])) for m in M) + " |")
w("t_ext", L)

c2 = pd.read_csv(f"{D}/e2cmp.csv")
L = ["| r_s | Bütçe | Karşılaştırma | Fark [%95 GA] | p (ham) | p (Holm) | TOST eşdeğer |", "|---|---|---|---|---|---|---|"]
for _, g in c2[c2.p_perm < 0.05].sort_values(["steps", "rs"], ascending=[True, False]).iterrows():
    L.append(f"| {rsf(g.rs)} | {'500 bin' if g.steps == 500_000 else '1 milyon'} | {g.A} − {g.B} | {f(g['diff'])} [{f(g.lo)}; {f(g.hi)}] | "
             f"{p(g.p_perm)} | {p(g.p_holm)}{' *' if g.sig else ''} | {'evet' if g.equiv else 'hayır'} |")
w("t_ext_cmp", L)

e3 = pd.read_csv(f"{D}/e3d.csv")
L = ["| r_s | Gözlem | IQL | VDN | QMIX |", "|---|---|---|---|---|"]
for r in [1.0, 0.25, 0.0]:
    for lab, dd in [("Tam", d), ("Kısıtlı", e3)]:
        g = dd[dd.rs == r].set_index("method")
        L.append(f"| {rsf(r)} | {lab} | " + " | ".join(f"{f(g.loc[m, 'ret_mean'])} [{f(g.loc[m, 'ret_lo'])}; {f(g.loc[m, 'ret_hi'])}]" for m in M) + " |")
w("t_obs", L)

e4 = pd.read_csv(f"{D}/e4d.csv").sort_values(["method", "rs", "lr"])
e4["lrk"] = e4.groupby(["method", "rs"]).cumcount().map({0: "2,5·10⁻⁴", 1: "5·10⁻⁴ (ana ayar)", 2: "10⁻³"})
L = ["| r_s | Öğrenme oranı | IQL | VDN | QMIX |", "|---|---|---|---|---|"]
for r in [1.0, 0.25, 0.0]:
    for lk in ["2,5·10⁻⁴", "5·10⁻⁴ (ana ayar)", "10⁻³"]:
        g = e4[(e4.rs == r) & (e4.lrk == lk)].set_index("method")
        L.append(f"| {rsf(r)} | {lk} | " + " | ".join(f"{f(g.loc[m, 'ret_mean'])} ± {f(g.loc[m, 'ret_sd'])}" for m in M) + " |")
w("t_lr", L)

e5 = pd.read_csv(f"{D}/e5cmp.csv"); e5d = pd.read_csv(f"{D}/e5d.csv")
L = ["| r_s | Ortalama kayıp (ana ayar) | Toplam kayıp | Fark [%95 GA] | p (Holm) | TOST eşdeğer |", "|---|---|---|---|---|---|"]
for _, g in e5.sort_values("rs", ascending=False).iterrows():
    a = e5d[(e5d.rs == g.rs) & (e5d.iql_sum == False)].iloc[0]; b = e5d[(e5d.rs == g.rs) & (e5d.iql_sum == True)].iloc[0]
    L.append(f"| {rsf(g.rs)} | {f(a.ret_mean)} ± {f(a.ret_sd)} | {f(b.ret_mean)} ± {f(b.ret_sd)} | {f(g['diff'])} [{f(g.lo)}; {f(g.hi)}] | {p(g.p_holm)} | {'evet' if g.equiv else 'hayır'} |")
w("t_iqlsum", L)

mx = pd.read_csv(f"{D}/matrix.csv")
print(mx.to_string(index=False))
for fn in ["e2bud", "e3cmp", "e3full", "e2slope", "e1slope"]:
    x = pd.read_csv(f"{D}/{fn}.csv"); keep = [k for k in ["rs", "steps", "method", "A", "B", "diff", "lo", "hi", "p_perm", "p_holm", "sig", "equiv", "slope", "slope_lo", "slope_hi"] if k in x]
    print(fn); print(x[keep].round(3).to_string(index=False))
c["absr"] = c.spearman.abs()
print("spearman median", round(c.spearman.median(), 3), "abs median", round(c.absr.median(), 3), round(c.spearman.min(), 3), round(c.spearman.max(), 3))
print("F1 sig", int(c.sig.sum()), "raw<0.05", int((c.p_perm < 0.05).sum()))
from analysis import holm
c["ph_sf"] = holm(c.p_signflip.values)
print("signflip sig", int((c.ph_sf < 0.05).sum())); print(c[(c.ph_sf < 0.05) != c.sig][["rs", "A", "B", "p_holm", "ph_sf"]].round(3).to_string(index=False))
h = pd.read_csv(f"{D}/heur.csv"); print(h.round(3).to_string(index=False))
for fn in sorted(os.listdir(O)):
    print("=====", fn); print(open(os.path.join(O, fn)).read())
