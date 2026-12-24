# ============================================================
# Cell G2 — INTERFERENCE COUPLING ACROSS GEOMETRIES AND FREQUENCIES
#
# What this answers
#   The paper's coordination conclusion rests on Proposition 2: when the
#   interference-to-noise ratio eps is small, the beam-selection subproblem
#   separates across base stations once the association is fixed. Section
#   VIII-A measures eps for ONE deployment (O1, 28 GHz) and finds it three
#   orders of magnitude below noise. The obvious objection is that this is a
#   property of that one scenario.
#
#   This cell measures eps on every scenario already archived on the Drive:
#
#       O1  @  28 GHz   (the deployment the paper studies)
#       O1  @  60 GHz
#       O1  @ 140 GHz
#       NYC @  28 GHz   (a genuinely different environment)
#
#   Same channel model, same averaging convention as eq. (4), same beam
#   selection rule. If eps stays far below unity across a 5x frequency range
#   AND a different city layout, the decoupling precondition is a property of
#   dense directional mmWave deployment, not of one ray-tracing scene --
#   which is exactly the "stated range of validity" the review asked for.
#
# Why no training is needed
#   eps is a property of the CHANNEL, not of a model or a train/test split.
#   Nothing here is learned, so no leakage question arises and the archived
#   groups can be used as they are. This is what makes the experiment cheap.
#
# Cost: ~20-30 minutes, CPU only. Reads only; writes one CSV and one JSON.
# ============================================================

import json
from pathlib import Path
import numpy as np

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/Thesis")
OUT = ROOT / "geometry_sweep"
OUT.mkdir(parents=True, exist_ok=True)

NOISE_VAR = 1e-9          # as used throughout the paper
B_RF = 8
N_GROUPS = 100            # per scenario; matches Cell 220T part (B)

# directory, split to read, human label, frequency
SCENARIOS = [
    ("spread64_clean_uid_v3", "test",  "O1  @  28 GHz  (paper)", 28),
    ("o1_60",                 "train", "O1  @  60 GHz",          60),
    ("o1_140",                "train", "O1  @ 140 GHz",         140),
    ("nyc_28",                "train", "NYC @  28 GHz",          28),
    ("nyc_28f",               "train", "NYC @  28 GHz (filt.)",  28),
]


def t220_se(gain):
    return np.log2(1.0 + np.maximum(np.asarray(gain, np.float64), 0.0) / NOISE_VAR)


def t220_naive_top(SE, budget):
    """Popularity initialisation, identical to Cell 220A."""
    active = []
    for m in range(SE.shape[1]):
        strongest = SE[:, m, :].argmax(axis=1)
        values, counts = np.unique(strongest, return_counts=True)
        order = np.argsort(counts)[::-1]
        chosen = [int(values[i]) for i in order[:budget]]
        if len(chosen) < budget:
            mean_quality = SE[:, m, :].mean(axis=0)
            for b in np.argsort(mean_quality)[::-1]:
                if int(b) not in chosen:
                    chosen.append(int(b))
                if len(chosen) == budget:
                    break
        active.append(sorted(chosen[:budget]))
    return active


rows, summary = [], {}

for folder, split, label, freq in SCENARIOS:
    d = ROOT / folder / split
    files = sorted(d.glob("g_*.npy"))[:N_GROUPS]
    if not files:
        print(f"  {label:26} no groups found at {d} — skipped")
        continue

    eps_all, e_all, dead = [], [], 0
    for f in files:
        G = np.load(f).astype(np.float64)
        if G.ndim != 3 or G.shape[1] < 2:
            continue
        M = G.shape[1]
        SE = t220_se(G)

        # users with no signal at all would make argmax meaningless; count and drop
        alive = G.reshape(len(G), -1).max(1) > 0
        dead += int((~alive).sum())
        if alive.sum() < 2:
            continue
        G, SE = G[alive], SE[alive]

        A = t220_naive_top(SE, B_RF)

        # eq. (4): each interferer contributes the MEAN gain over its active set
        mean_act = np.stack([G[:, m, A[m]].mean(1) for m in range(M)], 1)
        e_act = np.stack([SE[:, m, A[m]].max(1) for m in range(M)], 1)
        serving = e_act.argmax(1)
        idx = np.arange(len(serving))
        I = mean_act.sum(1) - mean_act[idx, serving]
        eps_all.append(I / NOISE_VAR)
        e_all.append(e_act[idx, serving])

    eps = np.concatenate(eps_all)
    e = np.concatenate(e_all)
    delta = np.log2(1.0 + eps)
    covered = delta < e

    q = {str(p): float(np.percentile(eps, p)) for p in (50, 90, 95, 99, 100)}
    summary[label] = dict(
        folder=folder, split=split, frequency_GHz=freq,
        groups=len(files), users=int(len(eps)), dropped_dead_users=dead,
        eps=q, eps_mean=float(eps.mean()),
        frac_eps_above_one=float((eps > 1).mean()),
        delta_max=float(delta.max()), e_min=float(e.min()),
        frac_delta_below_e=float(covered.mean()))
    for v, w in zip(eps, e):
        rows.append((label, freq, float(v), float(w)))

    print(f"  {label:26} {len(files):3} groups, {len(eps):6,} users   "
          f"median eps {q['50']:.3e}   max {q['100']:.3e}   "
          f"P[eps>1] {(eps > 1).mean():.4f}")

import csv
with open(OUT / "epsilon_across_geometries.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["scenario", "frequency_GHz", "eps_u", "e_u"])
    w.writerows(rows)
json.dump(summary, open(OUT / "epsilon_across_geometries.json", "w"), indent=2)

print("\n" + "=" * 78)
print("INTERFERENCE-TO-NOISE RATIO ACROSS GEOMETRIES")
print("=" * 78)
print(f"{'scenario':26}{'median':>12}{'99th':>12}{'max':>12}{'P[eps>1]':>11}"
      f"{'delta<e':>10}")
for k, v in summary.items():
    print(f"{k:26}{v['eps']['50']:12.3e}{v['eps']['99']:12.3e}"
          f"{v['eps']['100']:12.3e}{v['frac_eps_above_one']:11.4f}"
          f"{100*v['frac_delta_below_e']:9.1f}%")

print("\nHOW TO READ THIS")
print("  P[eps>1] is the fraction of users for whom interference exceeds noise.")
print("  If it is 0 everywhere, the deployment is noise-limited across the")
print("  whole range tested, and Proposition 2's precondition is not specific")
print("  to the scenario the paper studies.")
print("  'delta<e' is the fraction of users covered by Proposition 4 per user.")
print("\n  A scenario where eps is materially LARGER is the one worth retraining")
print("  on: that is where coordination has room to help, and where the")
print("  ablation of Section VIII-B should be repeated.")
print(f"\nsaved: {OUT/'epsilon_across_geometries.csv'}")
print("Cell G2 done")
