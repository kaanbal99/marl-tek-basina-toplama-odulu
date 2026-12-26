"""Makale sekilleri (Sekil 2-6). Girdi: data/ altindaki analiz ozetleri (analysis.py ciktilarindan)."""
import os, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = sys.argv[1] if len(sys.argv) > 1 else "data"
OUTD = sys.argv[2] if len(sys.argv) > 2 else "."
COL = {"IQL": "#0072B2", "VDN": "#E69F00", "QMIX": "#009E73"}
MK = {"IQL": "o", "VDN": "s", "QMIX": "^"}
M = ["IQL", "VDN", "QMIX"]
if "panel_letter" not in globals():
    def panel_letter(ax, letter, dx=-0.18, dy=1.02):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
tr = FuncFormatter(lambda v, p: ("%g" % round(v, 3)).replace(".", ",").replace("-", "−"))


def fmt(ax, x=True, y=True):
    if x: ax.xaxis.set_major_formatter(tr)
    if y: ax.yaxis.set_major_formatter(tr)


def rd(name):
    return pd.read_csv(os.path.join(D, name))


def save(fig, name):
    fig.savefig(os.path.join(OUTD, name), dpi=400)
    try:
        check_figure(fig, os.path.join(OUTD, name), final_width_in=7.2, min_pt=7)
    except NameError:
        pass
    plt.close(fig)


def fig2():
    d = rd("e1d.csv"); r = rd("e1r.csv"); h = rd("heur.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for k, (ax, lim) in enumerate(zip(axs, [(-0.55, 1.05), (-0.11, 0.11)])):
        hh = h[(h.rs >= lim[0]) & (h.rs <= lim[1])].sort_values("rs")
        ax.plot(hh.rs, np.maximum(hh.coord_ret, hh.solo_ret), color="#6B6B6B", ls=":", lw=1.2, zorder=1)
        off = {"IQL": -1, "VDN": 0, "QMIX": 1}
        for m in M:
            g = d[(d.method == m) & (d.rs >= lim[0]) & (d.rs <= lim[1])].sort_values("rs")
            dx = off[m] * (0.012 if k == 0 else 0.0025)
            rr = r[(r.method == m) & (r.rs >= lim[0]) & (r.rs <= lim[1])]
            ax.scatter(rr.rs + dx, rr.ret, s=4, color=COL[m], alpha=0.25, lw=0, zorder=2)
            ax.errorbar(g.rs + dx, g.ret_mean, yerr=[g.ret_mean - g.ret_lo, g.ret_hi - g.ret_mean], color=COL[m],
                        marker=MK[m], ms=3.5, lw=1.0, capsize=1.5, zorder=3, label=m)
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.set_xlabel("Tek başına toplama ödülü $r_s$"); fmt(ax)
        ax.set_xlim(*lim)
    axs[0].set_ylabel("Son değerlendirme getirisi")
    axs[0].set_title("Getiri, $r_s$ ≤ −0,1'de sıfırdır", loc="left")
    axs[1].set_title("Sıfır çevresi (ince ızgara)", loc="left")
    axs[0].text(-0.5, 3.07, "kural tabanlı referans", color="#6B6B6B", fontsize=7)
    axs[0].set_ylim(-0.1, 3.25); axs[1].set_ylim(-0.1, 3.25)
    axs[0].legend(frameon=False, loc="center left", fontsize=7)
    for a, l in zip(axs, "ab"):
        panel_letter(a, l)
    fig.tight_layout(); save(fig, "sekil2_getiri_rs.png")


def fig3():
    d = rd("e1d.csv")
    levels = sorted(d.rs.unique()); pos = {r: i for i, r in enumerate(levels)}
    lab = [("%g" % r).replace(".", ",").replace("-", "−") for r in levels]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    spec = [("coord_ep", "Koordineli toplama / bölüm"), ("solo_ep", "Bireysel toplama / bölüm"),
            ("failed_ep", "Başarısız toplama girişimi / bölüm"), ("collapse", "Çöken koşu oranı")]
    off = {"IQL": -0.2, "VDN": 0, "QMIX": 0.2}
    for ax, (m_, ylab) in zip(axs.flat, spec):
        ax.axvspan(pos[-0.1] - 0.5, pos[0.1] + 0.5, color="#CC79A7", alpha=0.07, lw=0)
        for m in M:
            g = d[d.method == m].sort_values("rs")
            x = np.array([pos[r] for r in g.rs]) + off[m]
            if m_ == "collapse":
                y = g.collapse_k / g.n; lo, hi = g.collapse_lo, g.collapse_hi
            else:
                y = g[m_ + "_mean"]; lo, hi = g[m_ + "_lo"], g[m_ + "_hi"]
            ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=COL[m],
                        marker=MK[m], ms=3, lw=0.9, capsize=1.2, label=m)
        ax.set_ylabel(ylab); fmt(ax, x=False)
    for ax in axs[1]:
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(lab, rotation=90)
        ax.set_xlabel("Tek başına toplama ödülü $r_s$")
    axs[0, 1].legend(frameon=False, fontsize=7, loc="upper left")
    axs[0, 1].text(pos[0], 2.2, "ince ızgara", ha="center", fontsize=7, color="#A0527F")
    for a, l in zip(axs.flat, "abcd"):
        panel_letter(a, l)
    fig.tight_layout(); save(fig, "sekil3_davranis.png")


def fig4():
    c = rd("e1c.csv"); sel = [1.0, 0.25, 0.0, -0.125]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, rs in zip(axs, sel):
        for m in M:
            g = c[(c.method == m) & (np.isclose(c.rs, rs))].sort_values("step")
            ax.fill_between(g.step / 1e3, g.lo, g.hi, color=COL[m], alpha=0.2, lw=0)
            ax.plot(g.step / 1e3, g["mean"], color=COL[m], lw=1.2, label=m)
        ax.set_title("$r_s$ = " + ("%g" % rs).replace(".", ",").replace("-", "−"), loc="left")
        ax.set_xlabel("Adım (bin)"); fmt(ax, x=False)
    axs[0].set_ylabel("Getiri (40 bölüm)")
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    for a, l in zip(axs, "abcd"):
        panel_letter(a, l, dx=-0.12)
    fig.tight_layout(w_pad=0.6); save(fig, "sekil4_ogrenme.png")


def fig5():
    c = rd("e2c.csv"); d = rd("e2d.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1.45]))
    ax = axs[0]
    for m in M:
        g = c[(c.method == m) & (c.steps == 1_000_000)].sort_values("step")
        ax.fill_between(g.step / 1e3, g.lo, g.hi, color=COL[m], alpha=0.2, lw=0)
        ax.plot(g.step / 1e3, g["mean"], color=COL[m], lw=1.2, label=m)
    ax.set_xlabel("Adım (bin)"); ax.set_ylabel("Getiri (40 bölüm)"); fmt(ax, x=False)
    ax.set_title("$r_s$ = 0, 1 milyon adım", loc="left"); ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax = axs[1]
    levels = sorted(d[d.steps == 500_000].rs.unique()); pos = {r: i for i, r in enumerate(levels)}
    off = {"IQL": -0.2, "VDN": 0, "QMIX": 0.2}
    for m in M:
        for st, mfc, ls in [(200_000, "white", ":"), (500_000, COL[m], "-")]:
            g = d[(d.method == m) & (d.steps == st) & d.rs.isin(levels)].sort_values("rs")
            x = np.array([pos[r] for r in g.rs]) + off[m]
            ax.errorbar(x, g.ret_mean, yerr=[g.ret_mean - g.ret_lo, g.ret_hi - g.ret_mean], color=COL[m], marker=MK[m],
                        mfc=mfc, ms=3, lw=0.9, ls=ls, capsize=1.2, label=f"{m}" if st == 500_000 else None)
    ax.set_xticks(range(len(levels))); ax.set_xticklabels([("%g" % r).replace(".", ",").replace("-", "−") for r in levels], rotation=90)
    ax.set_xlabel("Tek başına toplama ödülü $r_s$"); ax.set_ylabel("Son değerlendirme getirisi"); fmt(ax, x=False)
    ax.set_title("500 bin (dolu) ve 200 bin adım (boş)", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    for a, l in zip(axs, "ab"):
        panel_letter(a, l)
    fig.tight_layout(); save(fig, "sekil5_uzun_egitim.png")


def fig6():
    d3 = rd("e3d.csv"); d1 = rd("e1d.csv"); sel = [1.0, 0.25, 0.0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, rs in zip(axs, sel):
        for i, m in enumerate(M):
            for j, (dd, mk, lab) in enumerate([(d1, MK[m], "tam"), (d3, MK[m], "kısıtlı")]):
                g = dd[(dd.method == m) & np.isclose(dd.rs, rs)].iloc[0]
                x = i + (j - 0.5) * 0.3
                ax.errorbar([x], [g.ret_mean], yerr=[[g.ret_mean - g.ret_lo], [g.ret_hi - g.ret_mean]], color=COL[m],
                            marker=mk, mfc=COL[m] if j == 0 else "white", ms=4.5, capsize=2, lw=0, elinewidth=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(M)
        ax.set_title("$r_s$ = " + ("%g" % rs).replace(".", ",").replace("-", "−"), loc="left"); fmt(ax, x=False)
    axs[0].set_ylabel("Son değerlendirme getirisi")
    axs[2].text(0.98, 0.95, "dolu: tam gözlem\nboş: kısıtlı gözlem", transform=axs[2].transAxes, ha="right", va="top", fontsize=7)
    for a, l in zip(axs, "abc"):
        panel_letter(a, l, dx=-0.12)
    fig.tight_layout(); save(fig, "sekil6_gozlem.png")


if __name__ == "__main__":
    for f in [fig2, fig3, fig4, fig5, fig6]:
        f()
