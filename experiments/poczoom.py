"""
Structurally faithful d=1 simulation of ConfigZoom (the implementation retains
the legacy class name ``POCZoom``)
and an r-buffered fixed-margin baseline, for the paper
"Decentralized Lipschitz Bandits with Proximity Collisions".

Design notes (faithfulness):
  * State is a shared dyadic tree over X=[0,1] (d=1, so a node at depth h is an
    interval of width/diameter r=2^{-h}).  All N agents run the identical
    automaton on the public transcript, so the *play*-regret of the decentralized
    protocol equals that of this single shared simulation; coordination
    (signaling) rounds are lower-order and are accounted separately (Exp 4).
  * Index  U(u) = muhat(u) + rad(n(u)) + 2 L r(u),  rad(n)=sqrt(8 log(2B^3)/n),
    rad(0)=inf,  B=N T.  Path-minimal index  ubar(v) = min_{u >= v} U(u).
  * Witness selection: optimize the sum of ubar over a configuration of N points
    (witnesses), pairwise > rho, each inside an active leaf.  In d=1 this max is
    solved exactly by a DP over the finite per-leaf candidate grid used
    in the experiments.
  * Splitting on *charged* counts: a slot j is "coarse" iff r_j >= rbar/(2N),
    rbar = sum_j r_j; a sample delivered to a coarse slot's leaf is charged;
    a leaf splits when its charged count reaches n_split(r)=ceil(8 log(2B^3)/(L r)^2).
  * First-split episodes: episode length tau_k ends the moment the tightest
    coarse slot fills its split budget, so every episode produces >=1 split.

Regret is pseudo-regret: per round,  OPT - sum_j mu(y_j)  at the played
witnesses y_j (which are pairwise > rho, hence collision-free).  The algorithm
learns from noisy Bernoulli(mu) samples; regret uses the true mu.  Curves are
averaged over seeds.
"""

import math
import bisect
import numpy as np


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------
class Instance:
    def __init__(self, name, mu, rho, L, N, opt, features=None):
        self.name = name
        self.mu = mu            # vectorized-friendly scalar function mu(x)
        self.rho = rho
        self.L = L
        self.N = N
        self.opt = opt          # OPT_{N,rho} (per round)
        self.features = features or {}


def _cone(x, c, h, L):
    return max(0.0, h - L * abs(x - c))


def two_peaks(rho, L, N, r, height=None, s=None):
    """Two peaks jointly harvestable at separation rho + s (> rho) so OPT = 2 h,
    but no r-buffered protocol can place agents at both when s < 2r.

    - Faithful worst-case (Thm 4.5b): height = 1/4 min(1, L r), s = r/10.
    - For a learnable demo, pass an explicit `height` (and optionally `s`);
      then the barrier bites any margin r with 2r > s + 2 height/L."""
    if height is None:
        height = 0.25 * min(1.0, L * r)
    if s is None:
        s = r / 10.0
    a = 0.30
    b = a + rho + s
    mu = lambda x: max(_cone(x, a, height, L), _cone(x, b, height, L))
    # OPT computed from the actual instance (robust to peak overlap); for clean
    # sub-rho distinct peaks this equals 2*height.
    grid = np.linspace(0, 1, 6000)
    vals = np.array([mu(x) for x in grid])
    opt = _greedy_packing_value(grid, vals, rho, N)
    return Instance("two_peaks", mu, rho, L, N, opt,
                    features={"a": a, "b": b, "Delta": height, "s": s, "r": r,
                              "distinct": 2 * height / L <= rho})


def worst_case_uniform(rho, L, N):
    """z_pack = d = 1: a generic Lipschitz bump landscape (sum of a few cones)
    with no low-dimensional near-optimal structure -> worst-case slope 2/3."""
    rng = np.random.default_rng(12345)
    K = max(6, 2 * N)
    centers = np.sort(rng.uniform(0.05, 0.95, K))
    heights = rng.uniform(0.6, 1.0, K)

    def mu(x):
        return max(0.0, max(heights[i] - L * abs(x - centers[i]) for i in range(K)))

    # OPT approx: best N points pairwise > rho maximizing sum mu (grid search)
    grid = np.linspace(0, 1, 4000)
    vals = np.array([mu(x) for x in grid])
    opt = _greedy_packing_value(grid, vals, rho, N)
    return Instance("worst_case", mu, rho, L, N, opt,
                    features={"centers": centers, "heights": heights})


def _greedy_packing_value(grid, vals, rho, N):
    """Exact-ish OPT_{N,rho} via DP on a fine grid (max sum of N grid values,
    positions pairwise > rho)."""
    pos = grid
    nxt = np.searchsorted(pos, pos + rho, side="right")
    M = len(pos)
    NEG = -1e18
    f = np.full((M + 1, N + 1), NEG)
    f[:, 0] = 0.0
    for i in range(M - 1, -1, -1):
        j = nxt[i]
        for t in range(1, N + 1):
            take = vals[i] + f[j][t - 1]
            skip = f[i + 1][t]
            f[i][t] = take if take >= skip else skip
    return float(f[0][N])


# --------------------------------------------------------------------------
# POC-Zoom
# --------------------------------------------------------------------------
class Node:
    __slots__ = ("h", "k", "n", "s", "nc", "split")

    def __init__(self, h, k):
        self.h = h
        self.k = k
        self.n = 0        # total samples credited (path credit)
        self.s = 0.0      # sum of rewards credited
        self.nc = 0       # charged-sample count (for splitting)
        self.split = False


class POCZoom:
    def __init__(self, inst, T, seed=0, conf=8.0, log_arg=None):
        self.inst = inst
        self.T = T
        self.L = inst.L
        self.rho = inst.rho
        self.N = inst.N
        self.B = self.N * T
        # Exploration constant.  Faithful (rigorous high-probability) default is
        # conf=8, log_arg=2 B^3.  For finite-horizon experiments we use tighter
        # empirical confidence (e.g. conf=2, log_arg=T): this changes ONLY the
        # confidence-width constant, not the algorithm's structure, and is
        # standard so the asymptotic rate is visible at feasible horizons.
        if log_arg is None:
            log_arg = 2.0 * self.B ** 3
        self.beta = conf * math.log(max(log_arg, math.e))
        self.nodes = {(0, 0): Node(0, 0)}
        self.leaves = {(0, 0)}
        self.rng = np.random.default_rng(seed)
        # instrumentation
        self.n_episodes = 0

    def r_of(self, h):
        return 2.0 ** (-h)                    # d=1 diameter

    def n_split(self, h):
        r = self.r_of(h)
        return math.ceil(self.beta / (self.L * r) ** 2)

    def rad(self, n):
        return math.inf if n == 0 else math.sqrt(self.beta / n)

    def U(self, nd):
        muhat = nd.s / nd.n if nd.n > 0 else 0.0
        return muhat + self.rad(nd.n) + 2.0 * self.L * self.r_of(nd.h)

    def interval(self, h, k):
        w = 2.0 ** (-h)
        return k * w, (k + 1) * w

    def ubar_leaf(self, h, k):
        best = math.inf
        while True:
            best = min(best, self.U(self.nodes[(h, k)]))
            if h == 0:
                break
            h, k = h - 1, k // 2
        return best

    def candidates(self):
        """Per-leaf witness candidates (positions + leaf key + ubar).  A leaf
        wider than rho contributes several candidates spaced > rho (so a coarse
        leaf can host several witnesses)."""
        cs = []
        step = self.rho * 1.0000001
        for (h, k) in self.leaves:
            a, b = self.interval(h, k)
            ub = self.ubar_leaf(h, k)
            w = b - a
            if w <= self.rho:
                cs.append(((a + b) / 2.0, ub, (h, k)))
            else:
                x = a + step / 2.0
                while x < b:
                    cs.append((x, ub, (h, k)))
                    x += step
        cs.sort(key=lambda c: c[0])
        return cs

    def select(self):
        cs = self.candidates()
        pos = [c[0] for c in cs]
        val = [c[1] for c in cs]
        leaf = [c[2] for c in cs]
        M = len(cs)
        N = self.N
        nxt = [bisect.bisect_right(pos, p + self.rho + 1e-12) for p in pos]
        NEG = -1e18
        f = [[NEG] * (N + 1) for _ in range(M + 1)]
        for i in range(M + 1):
            f[i][0] = 0.0
        ch = [[None] * (N + 1) for _ in range(M + 1)]
        for i in range(M - 1, -1, -1):
            j = nxt[i]
            for t in range(1, N + 1):
                take = val[i] + f[j][t - 1]
                skip = f[i + 1][t]
                if take >= skip:
                    f[i][t] = take
                    ch[i][t] = ("take", j)
                else:
                    f[i][t] = skip
                    ch[i][t] = ("skip", i + 1)
        # reconstruct
        sel = []
        i, t = 0, N
        while t > 0 and i < M:
            act = ch[i][t]
            if act is None:
                break
            if act[0] == "take":
                sel.append(i)
                i = nxt[i]
                t -= 1
            else:
                i = i + 1
        witnesses = [(pos[i], leaf[i]) for i in sel]
        # feasibility fallback (should not trigger under N <= M(X,rho))
        assert len(witnesses) == N, f"selection placed {len(witnesses)}/{N}"
        return witnesses

    def _credit(self, h, k, cnt, succ):
        """Path credit: add cnt samples / succ successes to leaf (h,k) and all ancestors."""
        while True:
            nd = self.nodes[(h, k)]
            nd.n += cnt
            nd.s += succ
            if h == 0:
                break
            h, k = h - 1, k // 2

    def run(self, T=None):
        """Run play rounds and return cumulative pseudo-regret."""
        T = T or self.T
        reg = np.empty(T)
        cum = 0.0
        t = 0
        opt = self.inst.opt
        mu = self.inst.mu
        while t < T:
            witnesses = self.select()
            hs = [w[1][0] for w in witnesses]
            rs = [self.r_of(h) for h in hs]
            rbar = sum(rs)
            thresh = rbar / (2.0 * self.N)
            coarse = [j for j in range(self.N) if rs[j] >= thresh - 1e-15]
            # multiplicity of each leaf among coarse slots
            leafkeys = [w[1] for w in witnesses]
            # episode length: tightest coarse slot
            tau = math.inf
            for j in coarse:
                v = leafkeys[j]
                mj = leafkeys.count(v)  # multiplicity in whole selection
                nd = self.nodes[v]
                need = self.n_split(v[0]) - nd.nc
                tau = min(tau, max(1, math.ceil(need / mj)))
            tau = int(max(1, tau))
            tau = min(tau, T - t)

            # play tau rounds (vectorized cumulative-regret fill)
            perround_reward = sum(mu(w[0]) for w in witnesses)
            perround_regret = opt - perround_reward
            reg[t:t + tau] = cum + perround_regret * np.arange(1, tau + 1)
            cum += perround_regret * tau
            t += tau

            # credit samples (batched binomial per witness)
            charged_leaves = {}   # leafkey -> charged multiplicity
            for j, (x, v) in enumerate(witnesses):
                p = mu(x)
                succ = self.rng.binomial(tau, min(max(p, 0.0), 1.0))
                self._credit(v[0], v[1], tau, succ)
                if j in coarse:
                    charged_leaves[v] = charged_leaves.get(v, 0) + 1
            for v, mult in charged_leaves.items():
                self.nodes[v].nc += mult * tau

            # splits
            to_split = [v for v in list(self.leaves)
                        if self.nodes[v].nc >= self.n_split(v[0])]
            for v in to_split:
                h, k = v
                self.nodes[v].split = True
                self.leaves.discard(v)
                for kk in (2 * k, 2 * k + 1):
                    self.nodes[(h + 1, kk)] = Node(h + 1, kk)
                    self.leaves.add((h + 1, kk))
            self.n_episodes += 1

        return reg


# --------------------------------------------------------------------------
# r-buffered fixed-margin baseline (Paper 1 style safe-ball packing)
# --------------------------------------------------------------------------
class FixedMarginUCB:
    """r-buffered protocol: a *fixed public* packing of safe balls with centers
    pairwise > rho + 2r (radius r each).  A combinatorial UCB learns which N
    balls are best and plays their (oracle within-ball) optima.  Playing points
    from distinct balls keeps all played points > rho + 2r apart, so it is
    r-buffered; by Thm 4.5(a) its per-round reward is <= OPT_{<=N, rho+2r}."""

    def __init__(self, inst, r, seed=0, anchor_on_feature="a"):
        self.inst = inst
        self.r = r
        spacing = inst.rho + 2.0 * r
        anchor = inst.features.get(anchor_on_feature, 0.5)
        centers = set()
        c = anchor
        while c <= 1.0 + 1e-9:
            centers.add(round(c, 9))
            c += spacing
        c = anchor - spacing
        while c >= -1e-9:
            centers.add(round(c, 9))
            c -= spacing
        self.centers = sorted(x for x in centers if 0.0 <= x <= 1.0)
        # oracle within-ball optimum (strongest possible fixed-margin baseline)
        self.vals = np.array([self._ballsup(c) for c in self.centers])
        self.rng = np.random.default_rng(seed)

    def _ballsup(self, c):
        lo, hi = max(0.0, c - self.r), min(1.0, c + self.r)
        xs = np.linspace(lo, hi, 513)
        return max(self.inst.mu(x) for x in xs)

    def buffered_opt(self):
        """OPT_{<=N, rho+2r}: best sum of ball values over balls pairwise
        > rho+2r (all our centers already satisfy this) -> top-N ball values."""
        return float(np.sort(self.vals)[::-1][: self.inst.N].sum())

    def run(self, T, burn=30000):
        """Simulate the combinatorial-UCB transient explicitly; the tail is
        provably linear (per-round reward converges to buffered_opt <=
        OPT_{<=N,rho+2r}, Thm 4.5a), so extrapolate it exactly."""
        m = len(self.centers)
        N = self.inst.N
        opt = self.inst.opt
        n = np.zeros(m)
        s = np.zeros(m)
        Tb = min(T, burn)
        reg = np.empty(T)
        cum = 0.0
        vals = self.vals
        for t in range(Tb):
            with np.errstate(divide="ignore", invalid="ignore"):
                bonus = np.sqrt(2.0 * math.log(t + 2) / np.maximum(n, 1e-9))
            ucb = np.where(n > 0, s / np.maximum(n, 1) + bonus, np.inf)
            idx = np.argsort(-ucb)[:N]
            cum += opt - float(vals[idx].sum())
            reg[t] = cum
            draws = self.rng.random(len(idx)) < vals[idx]
            for a, i in enumerate(idx):
                s[i] += draws[a]
                n[i] += 1
        if T > Tb:
            forfeit = opt - self.buffered_opt()      # asymptotic per-round regret
            tail = cum + forfeit * np.arange(1, T - Tb + 1)
            reg[Tb:] = tail
        return reg
