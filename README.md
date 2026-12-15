# ConfigZoom experiments

Code for Figures J.1 and J.2 of *Decentralized Lipschitz Bandits with Proximity Collisions*. The experiments use synthetic rewards and fixed seeds.

Use Python 3.13.2 and run the commands from the repository root.

```sh
python -m pip install -r requirements.txt
python experiments/exp1_barrier.py
python experiments/exp4_decentralized.py
```

The scripts write Figure J.1 (stability barrier) to `figures/barrier/` and Figure J.2 (coordination accounting) to `figures/decentralized/`, in PDF and PNG formats. Both use the one-dimensional ConfigZoom simulator and its finite witness grid. The coordination experiment computes signaling cost from observed episode counts.
