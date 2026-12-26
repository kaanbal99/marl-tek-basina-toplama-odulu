"""Tum deneyleri (E1-E7) calistirir; her is sonucunu results/<ad>.json olarak yazar.
Kullanim: python run_all.py [islem_sayisi]"""
import json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bmarl as b

OUT = "results"
MAIN_RS = [1.0, 0.75, 0.625, 0.5, 0.25, 0.0, -0.125, -0.5]
NEAR_RS = [-0.10, -0.05, -0.025, -0.01, 0.01, 0.025, 0.05, 0.10]
ALL_RS = MAIN_RS + NEAR_RS
EXT_RS = [r for r in ALL_RS if r >= -0.05]          # uzatilmis egitim: tum koşularin coktugu duzeyler haric
METHODS = ["IQL", "VDN", "QMIX"]
SEL_RS = [1.0, 0.25, 0.0]
CLIMB = [[11, -30, 0], [-30, 7, 6], [0, 0, 5]]
EASY = [[10, 0, 0], [0, 5, 0], [0, 0, 2.5]]


def tag(r):
    return ("m" if r < 0 else "p") + ("%g" % abs(r)).replace(".", "_")


def jobs():
    J = []
    for m in METHODS:
        for r in ALL_RS:                                   # E1: sabit butce
            J.append(dict(name=f"E1_{m}_{tag(r)}", exp="E1", method=m, rs=[r] * 20, seeds=b.SEEDS, steps=200_000))
        for r in EXT_RS:                                   # E2: 500 bin adim
            J.append(dict(name=f"E2_{m}_{tag(r)}_500k", exp="E2", method=m, rs=[r] * 20, seeds=b.SEEDS, steps=500_000))
        J.append(dict(name=f"E2_{m}_p0_1M", exp="E2", method=m, rs=[0.0] * 20, seeds=b.SEEDS, steps=1_000_000))
        for r in SEL_RS:                                   # E3: kisitli gozlem
            J.append(dict(name=f"E3_{m}_{tag(r)}", exp="E3", method=m, rs=[r] * 20, seeds=b.SEEDS, steps=200_000, view=2))
        for lr in [2.5e-4, 1e-3]:                          # E4: ogrenme orani (10 tohum)
            for r in SEL_RS:
                J.append(dict(name=f"E4_{m}_{tag(r)}_lr{lr}", exp="E4", method=m, rs=[r] * 10, seeds=b.SEEDS[:10],
                              steps=200_000, lr=lr))
        for g in ["climbing", "easy"]:                     # E6: kontrol gorevleri
            J.append(dict(name=f"E6_{g}_{m}", exp="E6", method=m, game=g, steps=20_000, seeds=list(range(20))))
    for r in SEL_RS:                                       # E5: IQL kaybi ajanlar uzerinden toplam
        J.append(dict(name=f"E5_IQLsum_{tag(r)}", exp="E5", method="IQL", rs=[r] * 20, seeds=b.SEEDS, steps=200_000,
                      iql_sum=True))
    cost = lambda j: j["steps"] * len(j["seeds"]) * (1.4 if j["method"] == "QMIX" else 1.0) * (12 if j["exp"] == "E6" else 1)
    J.sort(key=lambda j: -cost(j))                         # uzun isler once
    return J


def run(j):
    path = os.path.join(OUT, j["name"] + ".json")
    if os.path.exists(path):
        return j["name"], 0.0
    t = time.time()
    if j["exp"] == "E6":
        r = b.matrix_game(j["method"], CLIMB if j["game"] == "climbing" else EASY, seeds=j["seeds"], steps=j["steps"])
        r["game"] = j["game"]
    else:
        kw = {k: v for k, v in j.items() if k not in ("name", "exp", "method", "rs")}
        r = b.train(j["method"], j["rs"], **kw)
    r["exp"] = j["exp"]; r["name"] = j["name"]
    json.dump(r, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return j["name"], time.time() - t


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    heur = {str(r): {pol: b.heuristic_eval(r, pol) for pol in ["coord", "solo"]} for r in ALL_RS}   # E7
    json.dump(heur, open(os.path.join(OUT, "E7_heuristic.json"), "w"))
    J = jobs()
    print(time.strftime("%H:%M:%S"), "is sayisi", len(J), flush=True)
    with Pool(n) as p:
        for k, (name, sec) in enumerate(p.imap_unordered(run, J), 1):
            print(time.strftime("%H:%M:%S"), f"{k}/{len(J)}", name, round(sec), flush=True)
    print("BITTI", flush=True)
