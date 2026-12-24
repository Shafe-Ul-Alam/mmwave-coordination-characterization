# ============================================================
# Cell 220U — JOINT DISTRIBUTION OF (eps_u, e_u)
#
# Why this cell exists
#   Proposition 4 bounds the PF-utility loss of deploying the noise-only
#   solution in the interference-limited system by
#
#       Delta J  <=  eta  +  U * |ln(1 - delta_max / e_min)| ,
#       delta_u = log2(1 + eps_u)
#
#   and it REQUIRES delta < e for every user it covers.
#
#   Cell 220T measured the two margins separately:
#       eps_max = 1.4366e-2  ->  delta_max = 0.020578 bits/s/Hz
#       5th-pct served SE (implied by Table V) ~ 2.5e-3 bits/s/Hz
#   so delta_max exceeds e_min by roughly 8x and the bound, stated with a
#   MAX over eps and a MIN over e, does not apply.
#
#   But taking max(eps) and min(e) independently is pessimistic: it pairs
#   the worst-interfered user with the worst-served one, and they need not
#   be the same user. The correct statement is PER USER. This cell measures
#   the joint distribution so the proposition can be stated over the subset
#   of users for which delta_u < e_u, with the remainder reported honestly
#   rather than hidden.
#
# Self-contained. No training, no checkpoints, no model loading.
# All helper names carry a t220_ prefix so nothing in the session is
# shadowed. Runtime ~2 minutes.
# ============================================================

import json
from pathlib import Path
import numpy as np

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

CLEAN_ROOT = Path("/content/drive/MyDrive/Thesis/spread64_clean_uid_v3")
TEST_DIR   = CLEAN_ROOT / "test"
Q1         = CLEAN_ROOT / "q1_data"
Q1.mkdir(parents=True, exist_ok=True)

NOISE_VAR = 1e-9
M, NB, B_RF = 3, 64, 8
N_GROUPS = 100            # same sample as Cell 220T part (B)


def t220_se(gain):
    return np.log2(1.0 + np.maximum(np.asarray(gain, np.float64), 0.0) / NOISE_VAR)


def t220_naive_top(SE, budget):
    """Popularity initialisation, faithful to Cell 220A."""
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


files = sorted(TEST_DIR.glob("g_*.npy"))
assert files, f"no clean held-out test groups in {TEST_DIR}"
files = files[:N_GROUPS]
print(f"measuring (eps_u, e_u) jointly on {len(files)} held-out test groups")

eps_all, e_all = [], []

for f in files:
    G = np.load(f)                       # (U, M, NB) channel power gains
    SE = t220_se(G)
    A = t220_naive_top(SE, B_RF)

    # ---- per user, per BS: best SE among that BS's ACTIVE beams ----
    e_act = np.stack([SE[:, m, A[m]].max(1) for m in range(M)], 1)     # (U, M)

    # ---- serving BS = the one giving the user its best active-beam SE ----
    serving = e_act.argmax(1)
    e_u = e_act[np.arange(len(serving)), serving]                       # bits/s/Hz

    # ---- interference: eq. (4), mean gain over each OTHER BS's active set
    mean_act = np.stack([G[:, m, A[m]].mean(1) for m in range(M)], 1)   # (U, M)
    I_u = mean_act.sum(1) - mean_act[np.arange(len(serving)), serving]
    eps_u = I_u / NOISE_VAR

    eps_all.append(eps_u)
    e_all.append(e_u)

eps = np.concatenate(eps_all)
e   = np.concatenate(e_all)
delta = np.log2(1.0 + eps)
U_total = len(eps)

# ------------------------------------------------------------------
# the quantity Proposition 4 actually needs
# ------------------------------------------------------------------
covered = delta < e
frac_cov = covered.mean()

print("\n" + "=" * 72)
print("(A) MARGINALS  (for cross-checking against Cell 220T)")
print("=" * 72)
for q in [50, 90, 95, 99, 100]:
    print(f"  eps_u  {q:5.1f}th : {np.percentile(eps, q):.4e}"
          f"      e_u  {q:5.1f}th : {np.percentile(e, q):.4e}")
print(f"  eps_max = {eps.max():.4e}  ->  delta_max = {delta.max():.6f} bits/s/Hz")
print(f"  e_min   = {e.min():.4e} bits/s/Hz")
print(f"  delta_max / e_min = {delta.max()/max(e.min(),1e-30):.2f}"
      f"   ({'bound inapplicable' if delta.max()>=e.min() else 'bound applies'})")

print("\n" + "=" * 72)
print("(B) JOINT  —  this is what the per-user statement needs")
print("=" * 72)
print(f"  users measured                     : {U_total:,}")
print(f"  users with delta_u < e_u (covered) : {covered.sum():,}  "
      f"({100*frac_cov:.3f}%)")
print(f"  users NOT covered                  : {(~covered).sum():,}  "
      f"({100*(1-frac_cov):.3f}%)")

if covered.any():
    ratio = delta[covered] / e[covered]
    per_user_loss = np.abs(np.log(1.0 - ratio))          # nats
    print(f"\n  among covered users, delta_u / e_u :")
    for q in [50, 90, 99, 100]:
        print(f"      {q:5.1f}th percentile : {np.percentile(ratio, q):.4e}")
    print(f"  mean per-user PF-utility loss bound : {per_user_loss.mean():.4e} nats")
    print(f"  implied bound for a 181-user group  : "
          f"{181*per_user_loss.mean():.4f} nats"
          f"   (covered users only)")

if (~covered).any():
    print(f"\n  uncovered users: delta_u/e_u ranges "
          f"{(delta[~covered]/e[~covered]).min():.2f} to "
          f"{(delta[~covered]/e[~covered]).max():.2f}")
    print("  -> for these the bound is vacuous and must be reported as such;")
    print("     they are the weakest-served users, not the worst-interfered ones.")

# are the two margins even correlated?
r = float(np.corrcoef(eps, e)[0, 1])
print(f"\n  corr(eps_u, e_u) = {r:+.4f}")
print("  -> if near zero, taking max(eps) with min(e) is indeed pessimistic,")
print("     because the worst-interfered and worst-served users are different.")

json.dump(dict(
    n_groups=len(files), n_users=int(U_total),
    eps_max=float(eps.max()), delta_max=float(delta.max()),
    e_min=float(e.min()),
    fraction_covered=float(frac_cov),
    mean_per_user_loss_nats=float(np.abs(np.log(1 - delta[covered]/e[covered])).mean())
        if covered.any() else None,
    corr_eps_e=r),
    open(Q1 / "Cell220U_joint_epsilon_emin.json", "w"), indent=2)

np.savez_compressed(Q1 / "Cell220U_joint_epsilon_emin.npz", eps=eps, e=e)
print(f"\nsaved: {Q1/'Cell220U_joint_epsilon_emin.json'}")
print("Cell 220U done")
