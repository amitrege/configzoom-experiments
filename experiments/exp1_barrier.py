"""
Experiment 1 -- the stability barrier (Theorem 4.5 / thm:barrier).

(a) On a two-peak instance, any r-buffered (fixed-margin) protocol forfeits one
    peak and suffers LINEAR regret, while ConfigZoom (adaptive witnesses, no
    margin) is sublinear.  We plot cumulative regret vs horizon T (each run
    calibrated to its own horizon) on log-log axes.
(b) The Theta(min{1,Lr}) law: on the worst instance for margin r (two peaks of
    height 1/4 min{1,Lr}), the buffered protocol's per-round regret forfeit
    OPT - OPT_{<=N,rho+2r} equals 1/4 min{1,Lr} exactly -- so margins must shrink.
"""
from pathlib import Path

import numpy as np
import poczoom as P
import plotstyle as PS
from plotstyle import C

PS.setup()
import matplotlib.pyplot as plt

SEEDS = list(range(6))


# ---------------- panel (a): regret vs T ----------------
def panel_a(ax):
    L, rho, h, s, N = 10.0, 0.06, 0.25, 0.015, 4
    inst = P.two_peaks(rho, L, N, r=0.05, height=h, s=s)
    Ts = np.unique(np.geomspace(2e4, 2e6, 9).astype(int))

    pz_runs = np.array([
        [P.POCZoom(inst, int(T), seed=sd, conf=1.0, log_arg=int(T)).run(int(T))[-1]
         for sd in SEEDS]
        for T in Ts
    ])
    pz = pz_runs.mean(axis=1)
    pz_std = pz_runs.std(axis=1)
    r = 0.05
    base_runs = np.array([
        [P.FixedMarginUCB(inst, r=r, seed=sd).run(int(T))[-1]
         for sd in SEEDS]
        for T in Ts
    ])
    base_r = base_runs.mean(axis=1)
    base_std = base_runs.std(axis=1)

    ax.plot(Ts, base_r, "-s", color=C["base"], mfc="white",
            label=rf"fixed margin $r={r}$  (slope ${PS.slope_label(Ts,base_r):.2f}$)")
    ax.fill_between(Ts, np.maximum(base_r - base_std, 1e-12), base_r + base_std,
                    color=C["base"], alpha=0.14, linewidth=0)
    ax.plot(Ts, pz, "-o", color=C["pz"],
            label=rf"ConfigZoom (adaptive)  (slope ${PS.slope_label(Ts,pz,lo=2):.2f}$)")
    ax.fill_between(Ts, np.maximum(pz - pz_std, 1e-12), pz + pz_std,
                    color=C["pz"], alpha=0.14, linewidth=0)

    # reference slopes
    ax.plot(Ts, base_r[0] * (Ts / Ts[0]) ** 1.0, ":", color=C["grey"], lw=1.3)
    ax.plot(Ts, pz[2] * (Ts / Ts[2]) ** 0.5, ":", color=C["grey"], lw=1.3)
    ax.annotate("slope 1\n(linear)", (Ts[-1], base_r[-1]), color=C["grey"],
                fontsize=9, ha="right", va="bottom")
    ax.annotate(r"slope $\frac{1}{2}$", (Ts[-1], pz[2] * (Ts[-1] / Ts[2]) ** 0.5),
                color=C["grey"], fontsize=9, ha="left", va="top")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"horizon $T$"); ax.set_ylabel(r"cumulative regret $\mathrm{Reg}(T)$")
    ax.set_title(r"(a) fixed-margin regret is linear, ConfigZoom's sublinear")
    ax.legend(loc="upper left")


# ---------------- panel (b): the Theta(Lr) law ----------------
def panel_b(ax):
    L, rho, N = 10.0, 0.05, 4
    rs = np.geomspace(0.004, 0.09, 14)
    forfeit = []
    for r in rs:
        Delta = 0.25 * min(1.0, L * r)
        inst = P.two_peaks(rho, L, N, r=r, height=Delta, s=r / 10.0)
        fb = P.FixedMarginUCB(inst, r=r)
        forfeit.append(inst.opt - fb.buffered_opt())
    forfeit = np.array(forfeit)
    theory = 0.25 * np.minimum(1.0, L * rs)

    ax.plot(rs, theory, "-", color=C["theory"], lw=1.6,
            label=r"theory $\frac{1}{4}\min\{1,Lr\}$")
    ax.plot(rs, forfeit, "o", color=C["base"], mfc="white", ms=7,
            label=r"measured forfeit $\mathrm{OPT}-\mathrm{OPT}_{\leq N,\rho+2r}$")
    ax.axvline(1.0 / L, color=C["grey"], ls=":", lw=1.2)
    ax.annotate(r"$r=1/L$", (1.0 / L, forfeit.min() * 1.15), color=C["grey"],
                fontsize=9, rotation=90, va="bottom", ha="right")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"safety margin $r$")
    ax.set_ylabel(r"per-round regret forfeit")
    ax.set_title(r"(b) a fixed margin costs $\Theta(\min\{1,Lr\})$ per round")
    ax.legend(loc="upper left")


fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
panel_a(axes[0])
panel_b(axes[1])
fig.tight_layout()
output_dir = Path(__file__).resolve().parent.parent / "figures" / "barrier"
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "fig_barrier.pdf", bbox_inches="tight")
fig.savefig(output_dir / "fig_barrier.png", bbox_inches="tight", dpi=150)
print("saved fig_barrier.{pdf,png}")
