"""
Experiment 4 -- decentralization costs only a lower-order additive term
(Cor 8.x + Proposition prop:leader, "no price of decentralization").

The decentralized team runs the SAME shared-tree automaton as a centralized
controller, but pays a coordination cost to disseminate reports over the
collision channel each episode.  We apply the paper's broadcast-backend
accounting to the observed episode count: N reports, O(log B) bits per report,
O(log N) rounds per broadcast, and at most N regret per signaling round.  The
episode count has a smaller horizon exponent than the main (play) regret.
The resulting curve is an accounting experiment, not a separate simulation of
the collision channel.
"""
import math
from pathlib import Path

import numpy as np
import poczoom as P
import plotstyle as PS
from plotstyle import C

PS.setup()
import matplotlib.pyplot as plt

SEEDS = list(range(5))
inst = P.worst_case_uniform(0.03, 3.0, 4)          # z=d=1, so the main term is largest -> cleanest separation
N = inst.N
Ts = np.unique(np.geomspace(5e4, 6e6, 9).astype(int))


def broadcast_coord(n_episodes, T):
    """Concrete representative of Lemma lem:sync's upper-bound accounting."""
    bits = 2 * math.ceil(math.log2(N * T))          # O(log B) per report
    rounds = N * bits * math.ceil(math.log2(N))     # N broadcasts per episode
    return n_episodes * rounds * N                  # at most N regret per round


play_runs = np.zeros((len(SEEDS), len(Ts)))
episode_runs = np.zeros((len(SEEDS), len(Ts)))
for i, T in enumerate(Ts):
    T = int(T)
    for s, sd in enumerate(SEEDS):
        pz = P.POCZoom(inst, T, seed=sd, conf=1.0, log_arg=T)
        play_runs[s, i] = pz.run(T)[-1]
        episode_runs[s, i] = pz.n_episodes

coord_runs = np.array([
    [broadcast_coord(episode_runs[s, i], int(T)) for i, T in enumerate(Ts)]
    for s in range(len(SEEDS))
])
total_runs = play_runs + coord_runs
play = play_runs.mean(axis=0)
coord = coord_runs.mean(axis=0)
total = total_runs.mean(axis=0)
play_std = play_runs.std(axis=0)
coord_std = coord_runs.std(axis=0)
total_std = total_runs.std(axis=0)
sp = PS.slope_label(Ts, play, lo=2)
sc = PS.slope_label(Ts, coord, lo=2)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

ax = axes[0]
ax.plot(Ts, play, "-o", color=C["cent"], label="centralized (play regret only)")
ax.fill_between(Ts, np.maximum(play - play_std, 1e-12), play + play_std,
                color=C["cent"], alpha=0.14, linewidth=0)
ax.plot(Ts, total, "-s", color=C["pz"], mfc="white",
        label="decentralized (play + broadcast signaling)")
ax.fill_between(Ts, np.maximum(total - total_std, 1e-12), total + total_std,
                color=C["pz"], alpha=0.14, linewidth=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"horizon $T$"); ax.set_ylabel(r"cumulative regret $\mathrm{Reg}(T)$")
ax.set_title(r"(a) decentralized tracks centralized")
ax.legend(loc="upper left")

ax = axes[1]
ax.plot(Ts, play, "-o", color=C["cent"], label=rf"main (play) regret  (slope ${sp:.2f}$)")
ax.fill_between(Ts, np.maximum(play - play_std, 1e-12), play + play_std,
                color=C["cent"], alpha=0.14, linewidth=0)
ax.plot(Ts, coord, "-D", color=C["base"], label=rf"coordination regret  (slope ${sc:.2f}$)")
ax.fill_between(Ts, np.maximum(coord - coord_std, 1e-12), coord + coord_std,
                color=C["base"], alpha=0.14, linewidth=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"horizon $T$"); ax.set_ylabel(r"cumulative regret")
ax.set_title(r"(b) coordination grows slower $\Rightarrow$ lower-order")
ax.legend(loc="upper left")

fig.suptitle(r"Broadcast coordination is a lower-order additive term",
             fontsize=12.5, y=1.02)
fig.tight_layout()
output_dir = Path(__file__).resolve().parent.parent / "figures" / "decentralized"
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "fig_decentralized.pdf", bbox_inches="tight")
fig.savefig(output_dir / "fig_decentralized.png", bbox_inches="tight", dpi=150)
print(f"saved. play slope={sp:.3f}  coord slope={sc:.3f}  (coord lower-order iff coord<play)")
print("overhead% (coord/total):", [f"{100*coord[i]/total[i]:.1f}" for i in range(len(Ts))])
