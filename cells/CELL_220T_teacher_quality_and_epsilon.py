# ============================================================
# Cell 220T — TEACHER OPTIMALITY GAP AND THE INTERFERENCE DISTRIBUTION
#
# Two measurements the manuscript currently cannot make, both of which a
# reviewer will ask for.
#
# (A) HOW GOOD IS THE REFERENCE SOLVER?
#     PF efficiency is normalised by Algorithm 1 (popularity initialisation
#     + swap refinement), whose distance from the optimum is unknown. That
#     makes the absolute level of every reported efficiency uninterpretable
#     and leaves eta in Proposition 4 unmeasured. On instances small enough
#     to enumerate exhaustively we measure it directly.
#
#     We also run the greedy maximiser of the submodular surrogate F_m --
#     the algorithm Theorem 1 actually covers -- so the paper can say
#     whether the (1-1/e) guarantee would have bought anything in practice.
#
# (B) WHAT IS THE WORST-CASE INTERFERENCE?
#     Proposition 4 assumes a uniform bound eps_u <= eps_max over users.
#     Section VIII-A only ever reported a MEDIAN, which cannot certify it.
#     This reports the full per-user distribution.
#
# Runtime: ~3 min for (A) at the default size, ~2 min for (B).
# No training, no checkpoints, no model loading.
# ============================================================

import itertools, json, time
from pathlib import Path
import numpy as np, pandas as pd

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

CLEAN_ROOT = Path("/content/drive/MyDrive/Thesis/spread64_clean_uid_v3")
TEST_DIR   = CLEAN_ROOT / "test"
Q1         = CLEAN_ROOT / "q1_data"
Q1.mkdir(parents=True, exist_ok=True)

NOISE_VAR = 1e-9
M, NB_FULL, B_RF_FULL = 3, 64, 8

# reduced instance: C(10,2)^3 = 91,125 joint configurations, enumerable
SMALL_NB, SMALL_B, SMALL_U = 10, 2, 20
N_INSTANCES = 200
RNG = np.random.default_rng(20261106)

# verified against Cell 220A (do not change: these define the teacher)
SWAP_PASSES           = 2
CANDIDATE_BEAMS       = 16
SCORING_PF_ITERATIONS = 2      # the teacher scores candidate swaps with only 2
                               # PF iterations; reproducing that matters, because
                               # a converged scorer would make the teacher look
                               # better than it is
EVAL_PF_ITERATIONS    = 12     # used ONLY for the final, fair comparison of
                               # every method against the exact optimum


def t220_se(gain):
    return np.log2(1.0 + np.maximum(np.asarray(gain, np.float64), 0.0) / NOISE_VAR)


# ---------------------------------------------------------------- PF solver
def pf_assoc(E, iters=EVAL_PF_ITERATIONS):
    """E: U x M effective SE. Returns (assignment, PF utility)."""
    a = E.argmax(1)
    for _ in range(iters):
        n = np.bincount(a, minlength=E.shape[1]).clip(min=1)
        a2 = (np.log(np.maximum(E, 1e-300)) - np.log(n)[None, :]).argmax(1)
        if (a2 == a).all():
            break
        a = a2
    n = np.bincount(a, minlength=E.shape[1]).clip(min=1)
    return a, float(np.sum(np.log(np.maximum(E[np.arange(len(a)), a] / n[a], 1e-300))))


def utility(SE, active, iters=EVAL_PF_ITERATIONS):
    E = np.stack([SE[:, m, sorted(active[m])].max(1) for m in range(SE.shape[1])], 1)
    return pf_assoc(E, iters)[1]


# ------------------------------------------- the deployed teacher (Cell 220A)
def t220_naive_top(SE, budget):
    """Popularity initialisation, faithful to Cell 220A."""
    active = []
    for m in range(SE.shape[1]):
        strongest = SE[:, m, :].argmax(axis=1)
        values, counts = np.unique(strongest, return_counts=True)
        order = np.argsort(counts)[::-1]
        chosen = [int(values[i]) for i in order[:budget]]
        if len(chosen) < budget:                     # the documented fallback
            mean_quality = SE[:, m, :].mean(axis=0)
            for b in np.argsort(mean_quality)[::-1]:
                if int(b) not in chosen:
                    chosen.append(int(b))
                if len(chosen) == budget:
                    break
        active.append(set(chosen[:budget]))
    return active


def t220_swap_refine(SE, active, budget, passes=SWAP_PASSES,
                candidate_count=CANDIDATE_BEAMS):
    """Swap refinement, faithful to Cell 220A."""
    active = [set(g) for g in active]
    best = utility(SE, active, SCORING_PF_ITERATIONS)
    for _ in range(passes):
        improved = False
        for m in range(SE.shape[1]):
            max_quality = SE[:, m, :].max(axis=0)
            unchosen = [int(b) for b in np.argsort(max_quality)[::-1]
                        if int(b) not in active[m]][:candidate_count]
            for b_out in list(active[m]):
                for b_in in unchosen:
                    trial = [set(g) for g in active]
                    trial[m].discard(int(b_out)); trial[m].add(int(b_in))
                    if len(trial[m]) != budget:
                        continue
                    v = utility(SE, trial, SCORING_PF_ITERATIONS)
                    if v > best + 1e-12:
                        best, active, improved = v, trial, True
        if not improved:
            break
    return active, best


# ------------------------- greedy maximiser of F_m (what Theorem 1 covers)
def greedy_Fm(SE, budget, assoc):
    """Fixed-association greedy on the shifted facility-location surrogate."""
    U, M_, NB = SE.shape
    active = []
    for m in range(M_):
        users = np.flatnonzero(assoc == m)
        if len(users) == 0:
            active.append(set(range(budget))); continue
        s = SE[users, m, :]
        kappa = max(s.min(), 1e-12)
        A, cur = set(), 0.0
        for _ in range(budget):
            best_b, best_gain = None, -np.inf
            for b in range(NB):
                if b in A:
                    continue
                cand = sorted(A | {b})
                val = np.maximum(np.log(s[:, cand] / kappa).max(1), 0.0).sum()
                if val - cur > best_gain:
                    best_gain, best_b, best_val = val - cur, b, val
            A.add(int(best_b)); cur = best_val
        active.append(A)
    return active


# ---------------------------------------- exact optimum (vectorised)
def exact_joint(SE, budget, chunk=8192):
    U, M_, NB = SE.shape
    subs = list(itertools.combinations(range(NB), budget))
    S = len(subs)
    bestE = np.empty((S, U, M_))
    for si, s in enumerate(subs):
        bestE[si] = SE[:, :, list(s)].max(2)
    combos = np.array(list(itertools.product(range(S), repeat=M_)), dtype=np.int32)
    best_v, best_c = -np.inf, None
    for i in range(0, len(combos), chunk):
        C = combos[i:i + chunk]
        E = np.stack([bestE[C[:, m], :, m] for m in range(M_)], axis=2)
        logE = np.log(np.maximum(E, 1e-300))
        a = E.argmax(2)
        for _ in range(EVAL_PF_ITERATIONS):
            n = np.stack([(a == m).sum(1) for m in range(M_)], 1).clip(min=1)
            a2 = (logE - np.log(n)[:, None, :]).argmax(2)
            if (a2 == a).all():
                break
            a = a2
        n = np.stack([(a == m).sum(1) for m in range(M_)], 1).clip(min=1)
        idx = np.arange(U)[None, :]; rows = np.arange(len(C))[:, None]
        v = (logE[rows, idx, a] - np.log(n)[rows, a]).sum(1)
        k = int(v.argmax())
        if v[k] > best_v:
            best_v, best_c = float(v[k]), C[k].copy()
    return best_v, [set(subs[j]) for j in best_c]


# ==================================================================
# (A) teacher quality on reduced instances
# ==================================================================
files = sorted(TEST_DIR.glob("g_*.npy"))
assert files, "clean held-out test groups not found"
print(f"(A) exact-optimum comparison on {N_INSTANCES} reduced instances "
      f"(NB={SMALL_NB}, B_RF={SMALL_B}, U={SMALL_U}, M={M})")

rows, t0 = [], time.time()
for k in range(N_INSTANCES):
    G = np.load(files[k % len(files)])
    ui = RNG.choice(G.shape[0], SMALL_U, replace=False)
    bi = RNG.choice(G.shape[2], SMALL_NB, replace=False)
    SE = t220_se(G[np.ix_(ui, range(M), bi)])

    v_exact, A_exact = exact_joint(SE, SMALL_B)
    A_init = t220_naive_top(SE, SMALL_B)
    v_init = utility(SE, A_init)
    A_teach, _ = t220_swap_refine(SE, A_init, SMALL_B)
    v_teach = utility(SE, A_teach)          # fair, converged re-score
    assoc = pf_assoc(np.stack([SE[:, m, sorted(A_teach[m])].max(1)
                               for m in range(M)], 1))[0]
    v_greedy = utility(SE, greedy_Fm(SE, SMALL_B, assoc))

    rows.append(dict(
        instance=k, exact=v_exact, popularity_only=v_init,
        teacher=v_teach, greedy_Fm=v_greedy,
        # utilities are sums of logs over U users; exp(delta/U) is the
        # geometric-mean-rate ratio, which is what PF efficiency measures
        teacher_ratio=float(np.exp((v_teach - v_exact) / SMALL_U)),
        popularity_ratio=float(np.exp((v_init - v_exact) / SMALL_U)),
        greedy_ratio=float(np.exp((v_greedy - v_exact) / SMALL_U)),
        teacher_optimal=bool(v_exact - v_teach < 1e-9)))
    if (k + 1) % 25 == 0:
        print(f"   {k+1}/{N_INSTANCES}  [{time.time()-t0:.0f}s]")

dfA = pd.DataFrame(rows)
dfA.to_csv(Q1 / "teacher_quality_reduced_instances.csv", index=False)

print("\n" + "=" * 72)
print("(A) TEACHER QUALITY  (geometric-mean-rate ratio to the exact optimum)")
print("=" * 72)
for col, lab in [("popularity_ratio", "popularity init only"),
                 ("teacher_ratio",    "popularity + swap (Algorithm 1)"),
                 ("greedy_ratio",     "greedy on F_m (Theorem 1)")]:
    print(f"  {lab:34} {dfA[col].mean():.4f} +/- {dfA[col].std():.4f} "
          f"| min {dfA[col].min():.4f}")
print(f"  Algorithm 1 reaches the exact optimum in "
      f"{100*dfA.teacher_optimal.mean():.1f}% of instances")
print(f"  implied eta (mean PF-utility shortfall, nats): "
      f"{(dfA.exact - dfA.teacher).mean():.4f}")
print("\n  -> this is the eta of Proposition 4, and it tells the reader how")
print("     much slack the PF-efficiency normaliser contains.")
print("  -> if greedy_Fm >= teacher, the (1-1/e)-guaranteed algorithm is also")
print("     the better one in practice and should be adopted as the teacher.")

# ==================================================================
# (B) interference-to-noise distribution over users
# ==================================================================
print(f"\n(B) interference distribution on {min(100,len(files))} full test groups "
      f"(NB={NB_FULL}, B_RF={B_RF_FULL}, averaging model of eq. (4))")
eps = []
for f in files[:100]:
    G = np.load(f)
    SE = t220_se(G)
    A = t220_naive_top(SE, B_RF_FULL)
    # eq. (4): each interferer contributes the MEAN gain over its active set
    mean_act = np.stack([G[:, m, sorted(A[m])].mean(1) for m in range(M)], 1)
    serving = mean_act.argmax(1)
    I = mean_act.sum(1) - mean_act[np.arange(len(serving)), serving]
    eps.append(I / NOISE_VAR)
eps = np.concatenate(eps)

qs = [50, 75, 90, 95, 99, 99.9, 100]
print("=" * 72)
print("(B) eps_u = I_u / sigma^2  over all users and groups")
print("=" * 72)
for q in qs:
    print(f"  {q:5.1f}th percentile : {np.percentile(eps, q):.4e}")
print(f"  fraction with eps > 1    : {np.mean(eps > 1):.6f}")
print(f"  mean                     : {eps.mean():.4e}")
print("\n  -> quote eps_max, not the median, wherever Proposition 4 is invoked.")
print("  -> Section VIII-A currently reports the median 7.67e-4; add these.")

json.dump(dict(
    reduced_instance=dict(NB=SMALL_NB, B_RF=SMALL_B, U=SMALL_U, M=M,
                          n_instances=N_INSTANCES),
    teacher_ratio_mean=float(dfA.teacher_ratio.mean()),
    greedy_ratio_mean=float(dfA.greedy_ratio.mean()),
    teacher_optimal_fraction=float(dfA.teacher_optimal.mean()),
    eta_mean_nats=float((dfA.exact - dfA.teacher).mean()),
    eps_percentiles={str(q): float(np.percentile(eps, q)) for q in qs},
    eps_fraction_above_one=float(np.mean(eps > 1))),
    open(Q1 / "Cell220T_teacher_quality_and_epsilon.json", "w"), indent=2)

print("\nCell 220T done")
