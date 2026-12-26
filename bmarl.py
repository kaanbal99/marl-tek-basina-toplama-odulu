"""
bmarl.py - Koordinasyon Izgarasi uzerinde IQL / VDN / QMIX (S bagimsiz kosu paralel, toplu tensorlerle).

Her kosu (tekrar) kendi ag agirliklarina, deneyim tekrar tamponuna, ortam kopyalarina ve
rastgele sayi uretecilerine sahiptir; kosular yalnizca hesaplama verimliligi icin ayni tensor
islemlerinde (torch.bmm) birlikte islenir. Gradyan kirpma ve Adam guncellemesi kosu basina
bagimsizdir.

Odul: bir hedefte k>=2 ajan ayni adimda "topla" secerse R_c = 1, tek ajan toplarsa r_s.
"""
import numpy as np, torch, torch.nn.functional as F, math, time

torch.set_num_threads(1)
ACT = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])  # bekle, yukari, asagi, sol, sag, topla
COLLECT = 5
SEEDS = list(range(1000, 1020))  # on kayitli tohum listesi (tekrar i -> tohum 1000+i)


# ----------------------------------------------------------------------------- ortam
class Env:
    """S x B paralel ortam. view=None: tam gozlem; view=v: Chebyshev uzakligi <= v icindeki
    hedefler ve diger ajan gorulur (kisitli gozlem)."""

    def __init__(self, S, B, rs, rngs, G=5, n=2, M=3, T=25, view=None):
        self.S, self.B, self.G, self.n, self.M, self.T, self.rs, self.view = S, B, G, n, M, T, rs, view
        self.rngs = rngs
        self.rs_arr = np.broadcast_to(np.asarray(rs, float).reshape(-1, 1), (S, 1)).astype(np.float32)  # kosu basina r_s
        self.obs_dim = 2 + 3 * M + 2 * (n - 1) + 1 + n + ((n - 1) if view is not None else 0)
        self.state_dim = 2 * n + 3 * M
        self.n_act = 6
        self.pos = np.zeros((S, B, n, 2), int)
        self.tgt = np.zeros((S, B, M, 2), int)
        self.alive = np.zeros((S, B, M))
        self.t = np.zeros((S, B), int)
        self.reset(np.ones((S, B), bool))

    def reset(self, mask):
        G, n, M = self.G, self.n, self.M
        for s in range(self.S):
            idx = np.where(mask[s])[0]
            if len(idx) == 0:
                continue
            cells = np.argsort(self.rngs[s].random((len(idx), G * G)), 1)[:, : n + M]
            xy = np.stack([cells // G, cells % G], -1)
            self.pos[s, idx] = xy[:, :n]
            self.tgt[s, idx] = xy[:, n:]
            self.alive[s, idx] = 1
            self.t[s, idx] = 0

    def state(self):
        g = self.G - 1
        S, B = self.S, self.B
        return np.concatenate([self.pos.reshape(S, B, -1) / g,
                               np.concatenate([self.tgt / g, self.alive[..., None]], -1).reshape(S, B, -1)],
                              -1).astype(np.float32)

    def obs(self):
        g = self.G - 1
        S, B, n = self.S, self.B, self.n
        eye = np.eye(n, dtype=np.float32)
        out = []
        for i in range(n):
            me = self.pos[:, :, i]                                    # S,B,2
            rel_t = self.tgt - me[:, :, None, :]                      # S,B,M,2
            vis_t = self.alive.copy()
            if self.view is not None:
                vis_t = vis_t * (np.abs(rel_t).max(-1) <= self.view)
            tf = np.concatenate([rel_t / g * vis_t[..., None], vis_t[..., None]], -1).reshape(S, B, -1)
            parts = [me / g, tf]
            for j in range(n):
                if j == i:
                    continue
                rel_o = self.pos[:, :, j] - me
                if self.view is None:
                    parts.append(rel_o / g)
                else:
                    vo = (np.abs(rel_o).max(-1, keepdims=True) <= self.view).astype(float)
                    parts += [rel_o / g * vo, vo]
            on = ((self.tgt == me[:, :, None, :]).all(-1) * self.alive).sum(-1, keepdims=True)
            parts += [on, np.broadcast_to(eye[i], (S, B, n))]
            out.append(np.concatenate(parts, -1))
        return np.stack(out, 2).astype(np.float32)                    # S,B,n,od

    def _nearest(self, pos):
        d = np.abs(pos[:, :, :, None, :] - self.tgt[:, :, None, :, :]).sum(-1)   # S,B,n,M
        d = np.where(self.alive[:, :, None, :] > 0, d, 99)
        return d.min(-1)

    def step(self, a):                                                # a: S,B,n
        prev = self.pos
        d0 = self._nearest(prev)
        self.pos = np.clip(prev + ACT[a], 0, self.G - 1)
        d1 = self._nearest(self.pos)
        moved = (self.pos != prev).any(-1)
        collecting = a == COLLECT
        any_live = self.alive.sum(-1) > 0
        r = np.zeros((self.S, self.B), np.float32)
        coord = np.zeros((self.S, self.B)); solo = np.zeros((self.S, self.B))
        contrib = np.zeros((self.S, self.B, self.n)); on_live = np.zeros((self.S, self.B, self.n), bool)
        for m in range(self.M):
            on = (self.pos == self.tgt[:, :, m][:, :, None, :]).all(-1) & (self.alive[:, :, m][..., None] > 0)
            on_live |= on
            oc = on & collecting
            k = oc.sum(-1)
            c = k >= 2; s1 = k == 1
            r += c * 1.0 + s1 * self.rs_arr
            self.alive[c | s1, m] = 0
            coord += c; solo += s1
            contrib += oc * (c | s1)[..., None]
        self.t += 1
        done = (self.alive.sum(-1) == 0) | (self.t >= self.T)
        info = dict(coord=coord, solo=solo, contrib=contrib,
                    failed=collecting & ~on_live, attempt=collecting, moved=moved,
                    wait=(~moved) & (~collecting),
                    approach=(d1 < d0) & any_live[..., None], live=np.broadcast_to(any_live[..., None], moved.shape))
        return r, done, info


# ----------------------------------------------------------------------------- toplu aglar
def lin(S, i, o, gens):
    """nn.Linear varsayilan baslatmasi (U(-1/sqrt(i), 1/sqrt(i))), kosu basina ayri uretec."""
    bd = 1 / math.sqrt(i)
    W = torch.stack([(torch.rand(i, o, generator=g) * 2 - 1) * bd for g in gens])
    b = torch.stack([(torch.rand(1, o, generator=g) * 2 - 1) * bd for g in gens])
    return [W.requires_grad_(), b.requires_grad_()]


def mlp(p, x, acts):
    for k in range(len(p) // 2):
        x = torch.baddbmm(p[2 * k + 1], x, p[2 * k])
        if acts[k] == "relu":
            x = F.relu(x)
    return x


class Agent:
    """Parametre paylasimli ajan agi: od -> 64 -> 64 -> A (ReLU), kosu basina ayri agirlik."""

    def __init__(self, S, od, A, gens, h=64):
        self.p = lin(S, od, h, gens) + lin(S, h, h, gens) + lin(S, h, A, gens)

    def __call__(self, x, p=None):
        return mlp(self.p if p is None else p, x, ["relu", "relu", None])


class Mixer:
    """QMIX karistirma agi; agirliklar duruma kosullu hiper-aglardan, |.| ile monoton."""

    def __init__(self, S, n, sd, gens, e=32):
        self.n, self.e = n, e
        self.w1 = lin(S, sd, 64, gens) + lin(S, 64, n * e, gens)
        self.b1 = lin(S, sd, e, gens)
        self.w2 = lin(S, sd, 64, gens) + lin(S, 64, e, gens)
        self.b2 = lin(S, sd, e, gens) + lin(S, e, 1, gens)

    @property
    def p(self):
        return self.w1 + self.b1 + self.w2 + self.b2

    def __call__(self, q, s, p=None):                                # q: S,N,n  s: S,N,sd
        p = self.p if p is None else p
        w1p, b1p, w2p, b2p = p[0:4], p[4:6], p[6:10], p[10:14]
        S, N = q.shape[:2]
        w1 = torch.abs(mlp(w1p, s, ["relu", None])).view(S, N, self.n, self.e)
        h = F.elu((q.unsqueeze(-1) * w1).sum(2) + mlp(b1p, s, [None]))
        w2 = torch.abs(mlp(w2p, s, ["relu", None]))
        return (h * w2).sum(-1) + mlp(b2p, s, ["relu", None]).squeeze(-1)


# ----------------------------------------------------------------------------- degerlendirme
def evaluate(agent, env):
    S, B, n = env.S, env.B, env.n
    env.reset(np.ones((S, B), bool))
    done = np.zeros((S, B), bool)
    acc = {k: np.zeros((S, B)) for k in ["ret", "coord", "solo"]}
    pa = {k: np.zeros((S, B, n)) for k in ["contrib", "failed", "attempt", "moved", "wait", "approach", "live"]}
    steps = np.zeros((S, B))
    while not done.all():
        with torch.no_grad():
            a = agent(torch.from_numpy(env.obs().reshape(S, B * n, -1))).argmax(-1).view(S, B, n).numpy()
        r, d, info = env.step(a)
        live = ~done
        acc["ret"] += r * live; acc["coord"] += info["coord"] * live; acc["solo"] += info["solo"] * live
        for k in pa:
            pa[k] += info[k] * live[..., None]
        steps += live
        done |= d
    return acc, pa, steps


def summarize(acc, pa, steps, M=3):
    """Kosu basina ozet; paydasi sifir olan oranlar NaN (tanimsiz) olarak doner."""
    out = {}
    tot = acc["coord"] + acc["solo"]
    out["ret"] = acc["ret"].mean(1)
    out["coord_ep"] = acc["coord"].mean(1)
    out["solo_ep"] = acc["solo"].mean(1)
    out["success_ep"] = tot.mean(1)
    out["completed"] = tot.mean(1) / M
    out["failed_ep"] = pa["failed"].sum(-1).mean(1)
    out["attempt_ep"] = pa["attempt"].sum(-1).mean(1)
    T = tot.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["coord_rate"] = np.where(T > 0, acc["coord"].sum(1) / np.maximum(T, 1), np.nan)
        c = pa["contrib"]; cs = c.sum(-1)
        sh = np.abs(c[..., 0] - c[..., 1]) / np.maximum(cs, 1)
        has = cs > 0
        out["imbalance"] = np.where(has.any(1), (sh * has).sum(1) / np.maximum(has.sum(1), 1), np.nan)
        st = steps.sum(1)[:, None]
        mv = pa["moved"].sum(1) / st; wt = pa["wait"].sum(1) / st
        lv = np.maximum(pa["live"].sum(1), 1)
        ap = pa["approach"].sum(1) / lv
        out["move_frac"] = mv.mean(-1); out["wait_frac"] = wt.mean(-1); out["approach_frac"] = ap.mean(-1)
        out["move_asym"] = np.where(mv.sum(-1) > 0, np.abs(mv[:, 0] - mv[:, 1]) / np.maximum(mv.sum(-1), 1e-9), np.nan)
        out["approach_asym"] = np.where(ap.sum(-1) > 0, np.abs(ap[:, 0] - ap[:, 1]) / np.maximum(ap.sum(-1), 1e-9), np.nan)
        # ajan basina hedef katkisi: daha az katki yapan ajanin payi (0.5 = esit)
        cc = c.sum(1)
        out["min_share"] = np.where(cc.sum(-1) > 0, cc.min(-1) / np.maximum(cc.sum(-1), 1), np.nan)
    return out


# ----------------------------------------------------------------------------- egitim
def train(method, rs, seeds=SEEDS, steps=200_000, B=8, lr=5e-4, gamma=0.95, buf=50_000, batch=64,
          tgt_every=200, eps_frac=0.3, eps_min=0.05, eval_every=10_000, eval_eps=40, final_eps=200,
          view=None, iql_sum=False, n=2, verbose=False):
    S = len(seeds)
    ss = [np.random.SeedSequence(s) for s in seeds]
    streams = [x.spawn(5) for x in ss]           # 0 ortam, 1 kesif, 2 ornekleme, 3 egri degerlendirme, 4 son degerlendirme
    R = lambda k: [np.random.default_rng(st[k]) for st in streams]
    env = Env(S, B, rs, R(0), n=n, view=view)
    ev = Env(S, eval_eps, rs, R(3), n=n, view=view)
    evf = Env(S, final_eps, rs, R(4), n=n, view=view)
    r_act, r_smp = R(1), R(2)
    od, sd, A = env.obs_dim, env.state_dim, env.n_act
    g_agent = [torch.Generator().manual_seed(s) for s in seeds]
    agent = Agent(S, od, A, g_agent)
    tagent = Agent(S, od, A, g_agent); tagent.p = [x.detach().clone() for x in agent.p]
    params = list(agent.p)
    mixer = tmix = None
    if method == "QMIX":
        g_mix = [torch.Generator().manual_seed(10_000 + s) for s in seeds]
        mixer = Mixer(S, n, sd, g_mix)
        tmix_p = [x.detach().clone() for x in mixer.p]
        params += mixer.p
    opt = torch.optim.Adam(params, lr=lr)
    O = np.zeros((S, buf, n, od), np.float32); O2 = np.zeros_like(O)
    St = np.zeros((S, buf, sd), np.float32); St2 = np.zeros_like(St)
    Aa = np.zeros((S, buf, n), np.int64); Rw = np.zeros((S, buf), np.float32); D = np.zeros((S, buf), np.float32)
    ptr = 0; size = 0; t = 0; upd = 0; curve = []
    o = env.obs(); s_ = env.state()
    ar = np.arange(S)[:, None]
    t0 = time.time()
    while t < steps:
        eps = max(eps_min, 1 - (1 - eps_min) * t / (eps_frac * steps))
        with torch.no_grad():
            a = agent(torch.from_numpy(o.reshape(S, B * n, od))).argmax(-1).view(S, B, n).numpy()
        for k in range(S):
            m = r_act[k].random((B, n)) < eps
            if m.any():
                a[k][m] = r_act[k].integers(A, size=m.sum())
        r, d, _ = env.step(a)
        o2 = env.obs(); s2 = env.state()
        sl = slice(ptr, ptr + B)
        O[:, sl], St[:, sl], Aa[:, sl], Rw[:, sl], O2[:, sl], St2[:, sl] = o, s_, a, r, o2, s2
        D[:, sl] = (d & (env.t < env.T)).astype(np.float32)          # zaman sinirinda kesilen bolumler bootstrap edilir
        ptr = (ptr + B) % buf; size = min(size + B, buf)
        if d.any():
            env.reset(d); o2 = env.obs(); s2 = env.state()
        o, s_ = o2, s2; t += B
        if size >= 1000:
            j = np.stack([r_smp[k].integers(size, size=batch) for k in range(S)])
            ob = torch.from_numpy(O[ar, j]).view(S, batch * n, od)
            o2b = torch.from_numpy(O2[ar, j]).view(S, batch * n, od)
            ab = torch.from_numpy(Aa[ar, j]); rb = torch.from_numpy(Rw[ar, j]); db = torch.from_numpy(D[ar, j])
            qa = agent(ob).view(S, batch, n, A).gather(-1, ab.unsqueeze(-1)).squeeze(-1)      # S,N,n
            with torch.no_grad():
                a2 = agent(o2b).view(S, batch, n, A).argmax(-1, keepdim=True)
                q2 = tagent(o2b).view(S, batch, n, A).gather(-1, a2).squeeze(-1)           # double DQN
            if method == "IQL":
                y = rb[..., None] + gamma * (1 - db[..., None]) * q2
                err = (qa - y) ** 2
                loss_s = err.sum(-1).mean(-1) if iql_sum else err.mean((-1, -2))
            elif method == "VDN":
                y = rb + gamma * (1 - db) * q2.sum(-1)
                loss_s = ((qa.sum(-1) - y) ** 2).mean(-1)
            else:
                sb = torch.from_numpy(St[ar, j]); s2b = torch.from_numpy(St2[ar, j])
                with torch.no_grad():
                    y = rb + gamma * (1 - db) * mixer(q2, s2b, tmix_p)
                loss_s = ((mixer(qa, sb) - y) ** 2).mean(-1)
            opt.zero_grad()
            loss_s.sum().backward()
            with torch.no_grad():                                     # kosu basina gradyan kirpma (norm 10)
                nrm = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in params))
                coef = torch.clamp(10.0 / (nrm + 1e-6), max=1.0)
                for p in params:
                    p.grad.mul_(coef.view(-1, *([1] * (p.dim() - 1))))
            opt.step(); upd += 1
            if upd % tgt_every == 0:
                tagent.p = [x.detach().clone() for x in agent.p]
                if mixer is not None:
                    tmix_p = [x.detach().clone() for x in mixer.p]
        if t % eval_every == 0:
            sm = summarize(*evaluate(agent, ev))
            curve.append(dict(step=t, ret=sm["ret"].tolist(), success=sm["success_ep"].tolist(),
                              coord=sm["coord_ep"].tolist()))
            if verbose:
                print(t, round(float(sm["ret"].mean()), 3), round(time.time() - t0, 1), flush=True)
    final = {k: v.tolist() for k, v in summarize(*evaluate(agent, evf)).items()}
    return dict(method=method, rs=np.broadcast_to(np.asarray(rs, float), (S,)).tolist(), seeds=list(seeds), steps=steps, lr=lr, view=view, iql_sum=iql_sum,
                curve=curve, final=final, secs=time.time() - t0)


# ----------------------------------------------------------------------------- kural tabanli referans
def heuristic_eval(rs, policy="coord", seeds=SEEDS, final_eps=200, view=None, n=2):
    """Son degerlendirme bolumlerinin (ayni tohumlar) uzerinde kural tabanli politika.
    coord: iki ajan max(d1,d2) en kucuk canli hedefe gider, ikisi de ustundeyken birlikte toplar.
    solo : her ajan en yakin canli hedefe gider ve tek basina toplar."""
    S = len(seeds)
    streams = [np.random.SeedSequence(s).spawn(5) for s in seeds]
    env = Env(S, final_eps, rs, [np.random.default_rng(st[4]) for st in streams], n=n, view=view)
    B = final_eps
    env.reset(np.ones((S, B), bool))
    done = np.zeros((S, B), bool)
    acc = {k: np.zeros((S, B)) for k in ["ret", "coord", "solo"]}
    pa = {k: np.zeros((S, B, n)) for k in ["contrib", "failed", "attempt", "moved", "wait", "approach", "live"]}
    steps = np.zeros((S, B))

    def toward(p, g):
        dx, dy = g[..., 0] - p[..., 0], g[..., 1] - p[..., 1]
        act = np.where(dx < 0, 1, np.where(dx > 0, 2, np.where(dy < 0, 3, np.where(dy > 0, 4, 0))))
        return act

    while not done.all():
        d = np.abs(env.pos[:, :, :, None, :] - env.tgt[:, :, None, :, :]).sum(-1)     # S,B,n,M
        big = np.where(env.alive[:, :, None, :] > 0, d, 999)
        if policy == "coord":
            cost = big.max(2) * 100 + big.sum(2)                                        # S,B,M
            m = cost.argmin(-1)
            g = np.take_along_axis(env.tgt, m[..., None, None].repeat(2, -1), 2)[:, :, 0]  # S,B,2
            a = np.stack([toward(env.pos[:, :, i], g) for i in range(n)], -1)
            both = np.stack([(env.pos[:, :, i] == g).all(-1) for i in range(n)], -1).all(-1)
            a[both] = COLLECT
        else:
            m = big.argmin(-1)                                                          # S,B,n
            g = np.take_along_axis(env.tgt[:, :, None].repeat(n, 2), m[..., None, None].repeat(2, -1), 3)[:, :, :, 0]
            a = toward(env.pos, g)
            onme = (env.pos == g).all(-1)
            a[onme] = COLLECT
        r, dd, info = env.step(a)
        live = ~done
        acc["ret"] += r * live; acc["coord"] += info["coord"] * live; acc["solo"] += info["solo"] * live
        for k in pa:
            pa[k] += info[k] * live[..., None]
        steps += live
        done |= dd
    return {k: v.tolist() for k, v in summarize(acc, pa, steps).items()}


# ----------------------------------------------------------------------------- matris oyunlari
def matrix_game(method, payoff, seeds=range(20), steps=20_000, batch=64, lr=5e-4, eps_frac=0.5, buf=5000):
    """Durumsuz iki ajanli matris oyunu: ayni ajan agi (girdi: ajan kimligi), ayni kayiplar.
    Odul tablosu payoff/|payoff|max ile olceklenir; sonuclar ozgun olcekte raporlanir."""
    P = np.asarray(payoff, float); scale = np.abs(P).max(); Ps = P / scale
    A = P.shape[0]; S = len(seeds); n = 2
    g = [torch.Generator().manual_seed(int(s)) for s in seeds]
    agent = Agent(S, n, A, g)
    params = list(agent.p)
    if method == "QMIX":
        mixer = Mixer(S, n, 1, [torch.Generator().manual_seed(10_000 + int(s)) for s in seeds]); params += mixer.p
    opt = torch.optim.Adam(params, lr=lr)
    rng = [np.random.default_rng(int(s)) for s in seeds]
    eye = torch.eye(n).unsqueeze(0).repeat(S, 1, 1)
    Abuf = np.zeros((S, buf, n), np.int64); Rbuf = np.zeros((S, buf), np.float32); ptr = 0; size = 0
    for t in range(steps):
        eps = max(0.05, 1 - 0.95 * t / (eps_frac * steps))
        with torch.no_grad():
            a = agent(eye).argmax(-1).numpy()
        for k in range(S):
            m = rng[k].random(n) < eps
            a[k][m] = rng[k].integers(A, size=m.sum())
        Abuf[:, ptr] = a; Rbuf[:, ptr] = Ps[a[:, 0], a[:, 1]]; ptr = (ptr + 1) % buf; size = min(size + 1, buf)
        if size >= batch:
            j = np.stack([rng[k].integers(size, size=batch) for k in range(S)]); ar = np.arange(S)[:, None]
            ab = torch.from_numpy(Abuf[ar, j]); rb = torch.from_numpy(Rbuf[ar, j])
            q = agent(eye)                                                 # S,n,A
            qa = torch.stack([q[:, i, :].gather(-1, ab[..., i]) for i in range(n)], -1)   # S,batch,n
            if method == "IQL":
                loss = ((qa - rb[..., None]) ** 2).mean((-1, -2))
            elif method == "VDN":
                loss = ((qa.sum(-1) - rb) ** 2).mean(-1)
            else:
                loss = ((mixer(qa, torch.ones(S, batch, 1)) - rb) ** 2).mean(-1)
            opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        a = agent(eye).argmax(-1).numpy()
    return dict(method=method, joint=a.tolist(), payoff=[float(P[x, y]) for x, y in a], scale=float(scale))
