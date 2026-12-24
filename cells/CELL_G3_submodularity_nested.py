# ============================================================
# Cell G3 — PROPER SUBMODULARITY TEST ON NESTED SETS
#
# What this replaces
#   Section IV-D currently reports a weak check: greedy was run and its
#   ACCEPTED marginal gains were observed to decrease. That is implied by
#   submodularity but does not imply it, because it inspects only the single
#   chain of sets greedy happens to visit and only the beam it happens to
#   accept. The paper says so explicitly and lists this cell as outstanding.
#
#   The definition requires, for ALL nested A subset-of B and ALL candidates
#   b not in B:
#
#       F(A + b) - F(A)   >=   F(B + b) - F(B)
#
#   This cell tests that directly, two ways:
#     (1) random nested pairs on realistic reduced instances, and
#     (2) EXHAUSTIVELY on a codebook small enough to enumerate every nested
#         pair and every candidate.
#
#   The exhaustive part is what upgrades the claim from "consistent with"
#   to "verified on these instances".
#
# Cost: ~5-10 minutes, CPU only, no training, no checkpoints.
# ============================================================

import itertools
import json
from pathlib import Path
import numpy as np

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/Thesis/spread64_clean_uid_v3")
TEST = ROOT / "test"
Q1 = ROOT / "q1_data"
Q1.mkdir(parents=True, exist_ok=True)

NOISE_VAR = 1e-9
TOL = 1e-9                 # absolute tolerance on the inequality
N_INSTANCES = 100          # real groups drawn from the held-out test split
PAIRS_PER_INSTANCE = 200   # random nested pairs each
SMALL_U, SMALL_NB = 20, 12 # reduced instance for the random test
EXH_U, EXH_NB = 8, 6       # tiny instance for the exhaustive test
N_EXHAUSTIVE = 20
RNG = np.random.default_rng(20261110)


def surrogate(s, A, kappa):
    """F_m of Theorem 1: shifted facility-location on a single BS.

    s is (users x beams) single-beam spectral efficiency for the users
    associated with this BS; kappa > 0 is the floor that makes F normalised
    and non-negative.
    """
    if not A:
        return 0.0
    return float(np.maximum(np.log(s[:, sorted(A)] / kappa).max(axis=1), 0.0).sum())


def marginal(s, A, b, kappa):
    return surrogate(s, A | {b}, kappa) - surrogate(s, A, kappa)


# ------------------------------------------------------------------
# 1. random nested pairs on reduced instances drawn from real channels
# ------------------------------------------------------------------
files = sorted(TEST.glob("g_*.npy"))
assert files, f"no held-out test groups at {TEST}"

tested = violations = 0
worst = -np.inf
worst_detail = None

print(f"1. random nested pairs  ({N_INSTANCES} real instances, "
      f"U={SMALL_U}, Nb={SMALL_NB})")
for k in range(N_INSTANCES):
    G = np.load(files[k % len(files)])
    ui = RNG.choice(G.shape[0], SMALL_U, replace=False)
    bi = RNG.choice(G.shape[2], SMALL_NB, replace=False)
    m = int(RNG.integers(0, G.shape[1]))
    s = np.log2(1.0 + np.maximum(G[np.ix_(ui, [m], bi)][:, 0, :], 0.0) / NOISE_VAR)
    kappa = max(float(s.min()), 1e-12)

    beams = list(range(SMALL_NB))
    for _ in range(PAIRS_PER_INSTANCE):
        nb = int(RNG.integers(2, SMALL_NB - 1))
        B = set(RNG.choice(beams, size=nb, replace=False).tolist())
        na = int(RNG.integers(1, len(B) + 1))
        A = set(list(B)[:na])                      # A is a subset of B
        rest = [b for b in beams if b not in B]
        if not rest:
            continue
        b = int(RNG.choice(rest))

        diff = marginal(s, B, b, kappa) - marginal(s, A, b, kappa)
        tested += 1
        if diff > worst:
            worst, worst_detail = diff, (k, m, sorted(A), sorted(B), b)
        if diff > TOL:
            violations += 1

print(f"   inequalities tested : {tested:,}")
print(f"   violations          : {violations}   (tolerance {TOL:g})")
print(f"   worst margin        : {worst:.3e}   (must be <= 0 up to tolerance)")

# ------------------------------------------------------------------
# 2. exhaustive: every nested pair, every candidate, tiny codebook
# ------------------------------------------------------------------
print(f"\n2. exhaustive  ({N_EXHAUSTIVE} instances, U={EXH_U}, Nb={EXH_NB}: "
      f"every nested pair, every candidate)")
all_sets = [set(c) for r in range(EXH_NB + 1)
            for c in itertools.combinations(range(EXH_NB), r)]
ex_tested = ex_viol = 0
ex_worst = -np.inf

for k in range(N_EXHAUSTIVE):
    G = np.load(files[k % len(files)])
    ui = RNG.choice(G.shape[0], EXH_U, replace=False)
    bi = RNG.choice(G.shape[2], EXH_NB, replace=False)
    m = int(RNG.integers(0, G.shape[1]))
    s = np.log2(1.0 + np.maximum(G[np.ix_(ui, [m], bi)][:, 0, :], 0.0) / NOISE_VAR)
    kappa = max(float(s.min()), 1e-12)

    cache = {frozenset(A): surrogate(s, A, kappa) for A in all_sets}
    for A in all_sets:
        fa = cache[frozenset(A)]
        for B in all_sets:
            if not A <= B:
                continue
            fb = cache[frozenset(B)]
            for b in range(EXH_NB):
                if b in B:
                    continue
                d = (cache[frozenset(B | {b})] - fb) - (cache[frozenset(A | {b})] - fa)
                ex_tested += 1
                ex_worst = max(ex_worst, d)
                if d > TOL:
                    ex_viol += 1

print(f"   inequalities tested : {ex_tested:,}")
print(f"   violations          : {ex_viol}")
print(f"   worst margin        : {ex_worst:.3e}")

# ------------------------------------------------------------------
# 3. monotonicity and normalisation, the other two requirements
# ------------------------------------------------------------------
print("\n3. the other two conditions the guarantee needs")
mono_viol = norm_viol = 0
for k in range(N_EXHAUSTIVE):
    G = np.load(files[k % len(files)])
    ui = RNG.choice(G.shape[0], EXH_U, replace=False)
    bi = RNG.choice(G.shape[2], EXH_NB, replace=False)
    m = int(RNG.integers(0, G.shape[1]))
    s = np.log2(1.0 + np.maximum(G[np.ix_(ui, [m], bi)][:, 0, :], 0.0) / NOISE_VAR)
    kappa = max(float(s.min()), 1e-12)
    if abs(surrogate(s, set(), kappa)) > 0:
        norm_viol += 1
    for A in all_sets:
        fa = surrogate(s, A, kappa)
        for b in range(EXH_NB):
            if b in A:
                continue
            if surrogate(s, A | {b}, kappa) - fa < -TOL:
                mono_viol += 1
print(f"   normalised, F(empty)=0 : {'PASS' if norm_viol == 0 else f'FAIL ({norm_viol})'}")
print(f"   monotone non-decreasing: {'PASS' if mono_viol == 0 else f'FAIL ({mono_viol})'}")

ok = (violations == 0 and ex_viol == 0 and mono_viol == 0 and norm_viol == 0)
print("\n" + "=" * 70)
print("VERDICT: " + ("all three conditions of Theorem 1 verified on these "
                     "instances" if ok else "A CONDITION FAILED — see above"))
print("=" * 70)
if ok:
    print("  Section IV-D can now say 'verified' rather than 'consistent with',")
    print(f"  citing {tested + ex_tested:,} inequalities including "
          f"{ex_tested:,} exhaustive ones.")

json.dump(dict(random_tested=int(tested), random_violations=int(violations),
               random_worst_margin=float(worst),
               exhaustive_tested=int(ex_tested), exhaustive_violations=int(ex_viol),
               exhaustive_worst_margin=float(ex_worst),
               monotonicity_violations=int(mono_viol),
               normalisation_violations=int(norm_viol),
               tolerance=TOL, all_passed=bool(ok)),
          open(Q1 / "Cell220G3_submodularity_nested.json", "w"), indent=2)
print(f"\nsaved: {Q1/'Cell220G3_submodularity_nested.json'}")
print("Cell G3 done")
