# ============================================================
# Cell G3 v2 — PROPER SUBMODULARITY TEST ON NESTED SETS
#
# WHY v2 EXISTS — the v1 failure was MY BUG, not a failed theorem
#   v1 reported 292 random and 494 exhaustive violations, worst margin
#   6.104e-05. I reproduced that number exactly in a sandbox and the cause is
#   float32 arithmetic: the archived gain arrays are float32, v1 never cast
#   them (Cell G2 did; I dropped it here), so F_m accumulates ~600 nats in
#   single precision. 600 * 1.2e-07 = 7e-05, which is the margin observed.
#   The same test in float64 gives 0 violations and a worst margin of 1.1e-13.
#   v1's absolute tolerance of 1e-9 was also wrong for a quantity of order
#   600; the tolerance has to scale with F.
#
#   Two changes, both mine to own:
#     - every array cast to float64 at load
#     - tolerance is RELATIVE: 1e-12 * F_m(full codebook)
#
# WHAT THE INVESTIGATION ALSO TURNED UP — a real defect in Theorem 1
#   The theorem as printed requires a floor with
#       0 < kappa <= min_{u,b} s_{u,b}.
#   The paper itself states, two paragraphs later, that "the ray-traced gains
#   include zeros". If any s_{u,b} = 0 then min s = 0 and NO positive kappa
#   satisfies the hypothesis: the condition as written is unsatisfiable on the
#   paper's own data. The conclusion is still true, but for a reason the proof
#   does not give.
#
#   The repair makes the theorem STRONGER, not weaker. Submodularity of
#       F(A) = sum_u h( max_{b in A} s_{u,b} )
#   needs only that h be NON-DECREASING -- concavity is not required, because
#   the marginal gain is governed by a max, not by curvature. Case analysis on
#   one user, with m_A <= m_B and candidate value s:
#       s >= m_B        : gain_A = h(s)-h(m_A) >= h(s)-h(m_B) = gain_B
#       m_A <= s < m_B  : gain_B = 0 <= gain_A
#       s < m_A         : both gains 0
#   so gain_A >= gain_B in every case, and summing over users preserves it.
#   Here h(m) = [log(m/kappa)]^+ is non-decreasing for ANY kappa > 0, so the
#   "kappa <= min s" hypothesis can simply be deleted.
#
#   Part 4 below tests that claim empirically, sweeping kappa up to the 95th
#   percentile of the positive spectral efficiencies -- i.e. with the [.]^+
#   clamp binding on most entries, far outside the printed hypothesis. If it
#   passes, Theorem 1 holds for arbitrary kappa > 0 and the paper can say so.
#
# Cost: ~10-15 minutes, CPU only, no training.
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
REL_TOL = 1e-12            # multiplied by F_m(full codebook) per instance
N_INSTANCES = 100
PAIRS_PER_INSTANCE = 200
SMALL_U, SMALL_NB = 20, 12
EXH_U, EXH_NB = 8, 6
N_EXHAUSTIVE = 20
RNG = np.random.default_rng(20261110)


def se(gain):
    """float64 throughout — this is the line v1 was missing."""
    g = np.asarray(gain, dtype=np.float64)
    return np.log2(1.0 + np.maximum(g, 0.0) / NOISE_VAR)


def surrogate(s, A, kappa):
    """F_m of Theorem 1: [max_{b in A} log(s/kappa)]^+ summed over users."""
    if not A:
        return 0.0
    with np.errstate(divide="ignore"):
        return float(np.maximum(np.log(s[:, sorted(A)] / kappa).max(axis=1),
                                0.0).sum())


def marginal(s, A, b, kappa):
    return surrogate(s, A | {b}, kappa) - surrogate(s, A, kappa)


def default_kappa(s):
    """The floor as the implementation actually sets it: the smallest POSITIVE
    spectral efficiency present. (min s itself is 0 wherever a gain is 0, which
    is exactly why the printed hypothesis cannot be met.)"""
    pos = s[s > 0]
    return max(float(pos.min()) if pos.size else 1e-12, 1e-12)


def draw(nu, nb, k):
    """One reduced instance from a real held-out test group."""
    G = np.load(files[k % len(files)])
    ui = RNG.choice(G.shape[0], nu, replace=False)
    bi = RNG.choice(G.shape[2], nb, replace=False)
    m = int(RNG.integers(0, G.shape[1]))
    return se(G[np.ix_(ui, [m], bi)][:, 0, :]), m


files = sorted(TEST.glob("g_*.npy"))
assert files, f"no held-out test groups at {TEST}"
probe = np.load(files[0])
print(f"groups: {len(files)}   stored dtype: {probe.dtype}   "
      f"shape {probe.shape}")
print(f"zero-gain entries in group 0: {100*(probe == 0).mean():.2f}%   "
      f"-> min s = 0, so 'kappa <= min s' is unsatisfiable here")

results = {}

# ------------------------------------------------------------------
# 1. random nested pairs, float64, relative tolerance
# ------------------------------------------------------------------
print(f"\n1. random nested pairs  ({N_INSTANCES} instances, "
      f"U={SMALL_U}, Nb={SMALL_NB}, float64)")
tested = violations = 0
worst = -np.inf
worst_rel = -np.inf
for k in range(N_INSTANCES):
    s, _ = draw(SMALL_U, SMALL_NB, k)
    kappa = default_kappa(s)
    scale = max(surrogate(s, set(range(SMALL_NB)), kappa), 1.0)
    tol = REL_TOL * scale
    beams = list(range(SMALL_NB))
    for _ in range(PAIRS_PER_INSTANCE):
        nb = int(RNG.integers(2, SMALL_NB - 1))
        B = set(RNG.choice(beams, size=nb, replace=False).tolist())
        na = int(RNG.integers(1, len(B) + 1))
        A = set(list(B)[:na])
        rest = [b for b in beams if b not in B]
        if not rest:
            continue
        b = int(RNG.choice(rest))
        d = marginal(s, B, b, kappa) - marginal(s, A, b, kappa)
        tested += 1
        worst = max(worst, d)
        worst_rel = max(worst_rel, d / scale)
        if d > tol:
            violations += 1
print(f"   inequalities tested : {tested:,}")
print(f"   violations          : {violations}   (relative tol {REL_TOL:g})")
print(f"   worst margin        : {worst:.3e}  absolute")
print(f"   worst margin        : {worst_rel:.3e}  relative to F_m(full)")
results["random"] = dict(tested=tested, violations=violations,
                         worst_absolute=float(worst),
                         worst_relative=float(worst_rel))

# ------------------------------------------------------------------
# 2. exhaustive: every nested pair, every candidate
# ------------------------------------------------------------------
print(f"\n2. exhaustive  ({N_EXHAUSTIVE} instances, U={EXH_U}, Nb={EXH_NB})")
all_sets = [set(c) for r in range(EXH_NB + 1)
            for c in itertools.combinations(range(EXH_NB), r)]
ex_tested = ex_viol = 0
ex_worst = -np.inf
ex_worst_rel = -np.inf
for k in range(N_EXHAUSTIVE):
    s, _ = draw(EXH_U, EXH_NB, k)
    kappa = default_kappa(s)
    cache = {frozenset(A): surrogate(s, A, kappa) for A in all_sets}
    scale = max(cache[frozenset(range(EXH_NB))], 1.0)
    tol = REL_TOL * scale
    for A in all_sets:
        fa = cache[frozenset(A)]
        for B in all_sets:
            if not A <= B:
                continue
            fb = cache[frozenset(B)]
            for b in range(EXH_NB):
                if b in B:
                    continue
                d = ((cache[frozenset(B | {b})] - fb)
                     - (cache[frozenset(A | {b})] - fa))
                ex_tested += 1
                ex_worst = max(ex_worst, d)
                ex_worst_rel = max(ex_worst_rel, d / scale)
                if d > tol:
                    ex_viol += 1
print(f"   inequalities tested : {ex_tested:,}")
print(f"   violations          : {ex_viol}")
print(f"   worst margin        : {ex_worst:.3e}  absolute")
print(f"   worst margin        : {ex_worst_rel:.3e}  relative")
results["exhaustive"] = dict(tested=ex_tested, violations=ex_viol,
                             worst_absolute=float(ex_worst),
                             worst_relative=float(ex_worst_rel))

# ------------------------------------------------------------------
# 3. monotonicity and normalisation
# ------------------------------------------------------------------
print("\n3. normalisation and monotonicity")
mono = norm = 0
mono_tested = 0
for k in range(N_EXHAUSTIVE):
    s, _ = draw(EXH_U, EXH_NB, k)
    kappa = default_kappa(s)
    scale = max(surrogate(s, set(range(EXH_NB)), kappa), 1.0)
    tol = REL_TOL * scale
    if abs(surrogate(s, set(), kappa)) > 0:
        norm += 1
    for A in all_sets:
        fa = surrogate(s, A, kappa)
        for b in range(EXH_NB):
            if b in A:
                continue
            mono_tested += 1
            if surrogate(s, A | {b}, kappa) - fa < -tol:
                mono += 1
print(f"   F(empty) = 0           : {'PASS' if norm == 0 else f'FAIL ({norm})'}")
print(f"   monotone non-decreasing: "
      f"{'PASS' if mono == 0 else f'FAIL ({mono})'}  "
      f"({mono_tested:,} increments)")
results["monotonicity"] = dict(tested=mono_tested, violations=mono)
results["normalisation"] = dict(violations=norm)

# ------------------------------------------------------------------
# 4. is the printed hypothesis "kappa <= min s" actually needed?
# ------------------------------------------------------------------
print("\n4. sweeping kappa OUTSIDE the printed hypothesis")
print("   (kappa above min s makes the [.]^+ clamp bind; the theorem as")
print("    printed does not cover this, but the repaired proof does)")
sweep = {}
for frac in [0.0, 0.25, 0.50, 0.75, 0.95]:
    tot = bad = 0
    w = -np.inf
    clamped = []
    for k in range(N_EXHAUSTIVE):
        s, _ = draw(EXH_U, EXH_NB, k)
        pos = s[s > 0]
        if pos.size == 0:
            continue
        kappa = (default_kappa(s) if frac == 0.0
                 else max(float(np.quantile(pos, frac)), 1e-12))
        clamped.append(float((s < kappa).mean()))
        cache = {frozenset(A): surrogate(s, A, kappa) for A in all_sets}
        scale = max(cache[frozenset(range(EXH_NB))], 1.0)
        tol = REL_TOL * scale
        for A in all_sets:
            for B in all_sets:
                if not A <= B:
                    continue
                for b in range(EXH_NB):
                    if b in B:
                        continue
                    d = ((cache[frozenset(B | {b})] - cache[frozenset(B)])
                         - (cache[frozenset(A | {b})] - cache[frozenset(A)]))
                    tot += 1
                    w = max(w, d)
                    bad += d > tol
    cl = 100 * float(np.mean(clamped)) if clamped else 0.0
    sweep[f"q{frac:.2f}"] = dict(tested=tot, violations=int(bad),
                                 worst=float(w), pct_below_floor=cl)
    print(f"   kappa at q{frac:4.2f} of positive s  "
          f"({cl:5.1f}% entries below floor): "
          f"{tot:,} tested, {bad} violations, worst {w:.3e}")
results["kappa_sweep"] = sweep

# ------------------------------------------------------------------
ok = (violations == 0 and ex_viol == 0 and mono == 0 and norm == 0)
sweep_ok = all(v["violations"] == 0 for v in sweep.values())
print("\n" + "=" * 74)
if ok and sweep_ok:
    print("VERDICT: Theorem 1's three conditions verified on these instances,")
    print("         AND verified for every kappa > 0 tested, including kappa")
    print("         far above min s where the printed hypothesis does not")
    print("         apply. Two consequences for the paper:")
    print(f"           - Sec. IV-D becomes 'verified' on {tested + ex_tested:,}")
    print(f"             inequalities, {ex_tested:,} of them exhaustive")
    print("           - the hypothesis 'kappa <= min s' is deleted, since it")
    print("             is unsatisfiable when gains include zeros and the")
    print("             result does not need it")
elif ok:
    print("VERDICT: conditions verified at the implementation's kappa, but the")
    print("         kappa sweep found violations -- the hypothesis is needed")
    print("         after all. Keep it, and state the satisfiable form.")
else:
    print("VERDICT: A CONDITION STILL FAILS — send the whole output back.")
print("=" * 74)

results["all_passed"] = bool(ok and sweep_ok)
results["relative_tolerance"] = REL_TOL
results["precision"] = "float64"
results["v1_defect"] = ("v1 used the stored float32 dtype and an absolute "
                        "tolerance of 1e-9 against a quantity of order 600; "
                        "its 292/494 violations were round-off")
json.dump(results, open(Q1 / "Cell220G3_submodularity_nested.json", "w"),
          indent=2)
print(f"\nsaved: {Q1/'Cell220G3_submodularity_nested.json'}")
print("Cell G3 v2 done")
