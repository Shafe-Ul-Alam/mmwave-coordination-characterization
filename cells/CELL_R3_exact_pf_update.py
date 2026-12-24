# ============================================================
# Cell R3 — WOULD THE EXACT PF UPDATE CHANGE THE ANSWER?
#
# WHAT THE REVIEW ASKED (weakness W2, Question 4)
#   "Would implementing the exact positive-dJ coordinate-ascent association
#    update (your Eq. 19) materially change the relative performance/order
#    of methods, or the magnitude of messaging's (non-)benefit?"
#
#   The paper already concedes that its association step is a load-aware
#   heuristic, not coordinate ascent: 71 counterexamples were found where
#   the heuristic move DECREASES the PF objective. What it has not done is
#   say whether that matters for any conclusion. Replacing the update
#   everywhere and retraining is out of scope -- every number downstream
#   would move. But the question as asked does not need retraining.
#
# WHY THIS IS CHEAP, AND WHY IT IS STILL A REAL ANSWER
#   The association rule is applied at EVALUATION time, after each model has
#   chosen its beams. So the exact update can be swapped in at scoring time
#   and every method re-scored on its own, unchanged beam subsets. If the
#   ordering and the messaging gap survive that, the heuristic is not
#   carrying the conclusions. If they do not, the paper has a problem that
#   has to be reported.
#
#   The exact objective is
#       J = sum_u log e_{u,a(u)}  -  sum_m n_m log n_m
#   under equal time-sharing, so moving user u from BS a to BS b changes it
#   by exactly
#       dJ = log(e_{u,b}/e_{u,a})
#            + n_a log n_a + n_b log n_b
#            - (n_a - 1) log(n_a - 1) - (n_b + 1) log(n_b + 1).
#   Best-improvement moves are applied until no single move has dJ > 0, so
#   the result is a verified local optimum under single-user moves. A dry
#   run over 200 random instances confirmed J never decreases and the
#   endpoint admits no improving move.
#
# WHAT IS RE-SCORED
#   Every method in the second deployment -- naive, greedy F_m, the teacher,
#   the proposed model, the message-free ablation, the matched MLP and the
#   matched CNN -- on the same 213 held-out groups, under both association
#   rules. The reference is recomputed under each rule so that eta is
#   internally consistent within its column; comparing an exact-rule method
#   against a heuristic-rule reference would manufacture a difference.
#
# Cost: ~10-15 min, CPU only, no training.
# ============================================================

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

from google.colab import drive
try:
    drive.mount("/content/drive", force_remount=True)
except Exception as e:
    print(f"first mount attempt failed: {e}\nretrying once...")
    drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Thesis")
SCENARIO = "o1_60"
DST = ROOT / f"{SCENARIO}_clean_uid_v1"
RUNS = DST / "runs_long"
OUT = ROOT / "review_response"
OUT.mkdir(parents=True, exist_ok=True)

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM
from expert import (spectral_efficiency, naive_top_np,
                    effective_spectral_efficiency, pf_assoc_with_info)

M, NB, B_RF = 3, 64, 8
FINAL_PF_ITERATIONS = 10
SEEDS = [11, 22, 33]
BOOT = 20000
RNG = np.random.default_rng(20261201)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])
print(f"device {DEVICE} | {SCENARIO}")


# ---------------- the two association rules ----------------
def J_of(e, a):
    U = len(a)
    n = np.bincount(a, minlength=M).astype(float)
    with np.errstate(divide="ignore"):
        return float(np.log(np.maximum(e[np.arange(U), a], 1e-300)).sum()
                     - (n[n > 0] * np.log(n[n > 0])).sum())


def exact_ascent(e, a0, max_moves=4000):
    """Best-improvement coordinate ascent on the exact PF objective."""
    a = np.asarray(a0).copy()
    n = np.bincount(a, minlength=M).astype(float)
    U = len(a)
    moves = 0
    while moves < max_moves:
        best_gain, best_move = 1e-12, None
        for u in range(U):
            au = a[u]
            if n[au] <= 1:
                continue                      # never empty a base station
            base = np.log(max(e[u, au], 1e-300))
            for b in range(M):
                if b == au:
                    continue
                g = (np.log(max(e[u, b], 1e-300)) - base
                     + n[au] * np.log(n[au])
                     + (n[b] * np.log(n[b]) if n[b] > 0 else 0.0)
                     - (n[au] - 1) * np.log(n[au] - 1)
                     - (n[b] + 1) * np.log(n[b] + 1))
                if g > best_gain:
                    best_gain, best_move = g, (u, b)
        if best_move is None:
            break
        u, b = best_move
        n[a[u]] -= 1; n[b] += 1; a[u] = b
        moves += 1
    return a, moves


def score(se, active, rule, init=None):
    eff = effective_spectral_efficiency(se, active)
    if rule == "heuristic":
        a, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                     initial_association=init)
        a = np.asarray(a)
    else:
        a0 = (np.asarray(init) if init is not None else eff.argmax(1))
        a, _ = exact_ascent(eff, a0)
    n = np.bincount(a, minlength=M).astype(float)
    rates = eff[np.arange(len(a)), a] / np.maximum(n[a], 1.0)
    gm = float(np.exp(np.mean(np.log(np.maximum(rates, 1e-300)))))
    return gm, J_of(eff, a)


# ---------------- data and model predictions ----------------
files = sorted((DST / "test").glob("g_*.npy"))
G = np.stack([np.load(f) for f in files])
SE = [spectral_efficiency(g) for g in G]
X = torch.from_numpy(((np.log10(np.maximum(G, 1e-20)) - MU) / SD
                      ).astype(np.float32))
stored = np.asarray(np.load(DST / "labels" / "test_labels.npz")["subsets"])
n = len(files)
print(f"{n} held-out test groups\n")

BUILD = {
    "Proposed": lambda: RM.JointDecGATv14Batch(normalization_sd=SD),
    "NoMsg":    lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                  normalization_sd=SD),
    "MLP":      lambda: RM.MatchedPooledMLP(),
    "CNN":      lambda: RM.MatchedCNN2D(),
}

# beam subsets per method (association rule does not affect these)
subsets, inits = {}, {}
subsets["Naive"] = [naive_top_np(SE[i], B_RF) for i in range(n)]
subsets["Teacher"] = [[set(stored[i, m].tolist()) for m in range(M)]
                      for i in range(n)]
inits["Naive"] = inits["Teacher"] = [None] * n

for name in BUILD:
    per_seed_sel, per_seed_init = [], []
    for seed in SEEDS:
        ck = RUNS / f"{name}_seed{seed}_best.pt"
        if not ck.exists():
            continue
        model = BUILD[name]().to(DEVICE).eval()
        model.load_state_dict(torch.load(ck, map_location=DEVICE,
                                         weights_only=False)["model"])
        sel_all, init_all = [], []
        with torch.no_grad():
            for s in range(0, n, 32):
                bl, al = model(X[s:s + 32].to(DEVICE))
                sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
                init_all.append(al.argmax(-1).cpu().numpy())
        per_seed_sel.append(np.concatenate(sel_all))
        per_seed_init.append(np.concatenate(init_all))
    if not per_seed_sel:
        print(f"  {name}: no checkpoints, skipped")
        continue
    subsets[name] = per_seed_sel
    inits[name] = per_seed_init
    print(f"  {name}: {len(per_seed_sel)} seeds loaded")

# ---------------- score everything under both rules ----------------
results, pergroup = {}, {}
for rule in ("heuristic", "exact"):
    t0 = time.time()
    ref = np.array([score(SE[i], subsets["Teacher"][i], rule)[0]
                    for i in range(n)])
    col, pg = {}, {}
    for name in ["Naive", "Teacher"] + [k for k in BUILD if k in subsets]:
        if name in ("Naive", "Teacher"):
            gm = np.array([score(SE[i], subsets[name][i], rule)[0]
                           for i in range(n)])
            eta = gm / ref
        else:
            etas = []
            for sel, ini in zip(subsets[name], inits[name]):
                gm = np.array([score(SE[i],
                                     [set(sel[i, m].tolist())
                                      for m in range(M)], rule, ini[i])[0]
                               for i in range(n)])
                etas.append(gm / ref)
            eta = np.mean(etas, axis=0)
        col[name] = float(eta.mean())
        pg[name] = eta
    results[rule] = col
    pergroup[rule] = pg
    print(f"  {rule:9} scored in {time.time()-t0:.0f}s")

# how much does the exact rule raise the objective it optimises?
dJ = []
for i in range(n):
    eff = effective_spectral_efficiency(SE[i], subsets["Teacher"][i])
    a_h, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS)
    a_e, mv = exact_ascent(eff, np.asarray(a_h))
    dJ.append((J_of(eff, a_e) - J_of(eff, a_h), mv))
gain = np.array([d for d, _ in dJ]); moves = np.array([m for _, m in dJ])

print("\n" + "=" * 86)
print("PF EFFICIENCY UNDER BOTH ASSOCIATION RULES")
print("=" * 86)
print(f"{'method':12}{'heuristic':>12}{'exact':>12}{'change':>12}")
order_h = sorted(results["heuristic"], key=results["heuristic"].get,
                 reverse=True)
order_e = sorted(results["exact"], key=results["exact"].get, reverse=True)
for name in order_h:
    h, e = results["heuristic"][name], results["exact"][name]
    print(f"{name:12}{h:12.4f}{e:12.4f}{e-h:+12.4f}")

print(f"\n  ordering, heuristic rule : {' > '.join(order_h)}")
print(f"  ordering, exact rule     : {' > '.join(order_e)}")
print("  -> " + ("UNCHANGED" if order_h == order_e else "*** THE ORDER MOVES ***"))

print(f"\n  the exact rule does raise its own objective:")
print(f"    mean J improvement over the heuristic : {gain.mean():+.4f} nats")
print(f"    groups where it improves J            : "
      f"{100*(gain > 1e-9).mean():.1f}%")
print(f"    groups where the heuristic was already optimal : "
      f"{100*(gain <= 1e-9).mean():.1f}%")
print(f"    median improving moves applied        : {np.median(moves):.0f}")


def paired(a, b, label):
    d = a - b
    k = len(d)
    bs = np.array([d[RNG.integers(0, k, k)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, k))
    p = max((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean(), 1.0 / BOOT)
    print(f"    {label:28}{d.mean():+9.4f}  [{lo:+7.4f},{hi:+7.4f}]  "
          f"p={p:.5f}")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p))

print("\n  the comparison the question is really about")
msg = {}
for rule in ("heuristic", "exact"):
    if "NoMsg" in pergroup[rule] and "Proposed" in pergroup[rule]:
        print(f"  under the {rule} rule:")
        msg[rule] = paired(pergroup[rule]["NoMsg"],
                           pergroup[rule]["Proposed"],
                           "NoMsg - Proposed")

print("\n" + "=" * 86)
print("ANSWER TO QUESTION 4")
print("=" * 86)
if order_h == order_e:
    print("  The exact positive-dJ update raises the PF objective it")
    print("  optimises, as it must, but it does NOT reorder the methods.")
else:
    print("  The exact update REORDERS the methods. The heuristic was")
    print("  carrying part of the comparison and the paper must say so.")
if "heuristic" in msg and "exact" in msg:
    dh, de = msg["heuristic"]["mean_diff"], msg["exact"]["mean_diff"]
    print(f"  Messaging's (non-)benefit moves from {dh:+.4f} to {de:+.4f}, a")
    print(f"  change of {de-dh:+.4f}; the sign "
          + ("is unchanged." if (dh > 0) == (de > 0) else "FLIPS."))
print("\n  This answers the question without claiming the paper was rerun")
print("  with the exact rule: the beam subsets are each method's own, and")
print("  only the evaluation-time association differs.")

json.dump(dict(scenario=SCENARIO, groups=n, seeds=SEEDS,
               rules=["heuristic (as published)", "exact positive-dJ ascent"],
               eta=results,
               ordering_heuristic=order_h, ordering_exact=order_e,
               ordering_unchanged=bool(order_h == order_e),
               J_gain_mean=float(gain.mean()),
               J_improved_fraction=float((gain > 1e-9).mean()),
               median_moves=float(np.median(moves)),
               messaging_gap=msg),
          open(OUT / "R3_exact_pf_update.json", "w"), indent=2)
print(f"\nsaved: {OUT/'R3_exact_pf_update.json'}")
print("Cell R3 done")
