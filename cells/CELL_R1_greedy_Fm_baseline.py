# ============================================================
# Cell R1 — THE GREEDY F_m BASELINE, AT FULL SCALE, ON BOTH DEPLOYMENTS
#
# WHY THIS IS FIRST
#   The review raises it twice -- as a weakness ("the greedy F_m baseline
#   with a formal (1-1/e) guarantee is validated on reduced instances but is
#   not included as a main-line baseline in the large-scale charts") and as
#   Question 1 -- and names it in the overall assessment as one of three
#   things that would make the paper "a strong candidate for publication at
#   a top venue". It is also the cheapest of the three: no training, no new
#   architecture, no regenerated channels.
#
#   It matters more than its cost suggests. Greedy on F_m is the ONLY method
#   in the paper carrying a proved approximation guarantee. Without it at
#   full scale the reader cannot tell whether Algorithm 1 (popularity plus
#   swap refinement, no guarantee) is doing better or worse than the
#   principled alternative, and Theorem 1 sits in the paper unconnected to
#   any row of any table.
#
# WHAT GREEDY MAXIMISES
#   Exactly the F_m of Theorem 1, in the dummy-beam form the repaired proof
#   uses:  F_m(A) = sum_u max_{b in A union {b0}} log(s_ub / kappa), with the
#   dummy beam b0 contributing 0. Written that way the marginal gain of a
#   beam is a one-line vector operation and the implementation is visibly
#   the same object the theorem is about.
#
#   kappa follows the same rule as Cell G3: the smallest POSITIVE spectral
#   efficiency in the instance. G3 showed the result holds for any kappa>0,
#   so this choice is a convention, not a tuning knob.
#
# WHAT IS COMPARED, AND AGAINST WHAT REFERENCE
#   Every method is scored the same way the paper scores everything else:
#   PF association at FINAL_PF_ITERATIONS=10, geometric-mean rate, divided
#   by the search reference on the same group.
#
#   The reference is recomputed here with the deployed teacher rather than
#   read from a file, so that greedy and the reference come from one code
#   path. That creates a check worth having: the recomputed naive efficiency
#   on the main deployment must land on the 0.9002 the paper prints. If it
#   does not, the reference did not reproduce and nothing else in this cell
#   should be believed. The cell says so either way.
#
# WHAT THIS CELL MIGHT SHOW, INCLUDING THE UNWELCOME OUTCOME
#   On reduced instances the deployed teacher already scored slightly ABOVE
#   greedy (0.9917 against 0.9902). If that holds at full scale, the honest
#   reading is that the guarantee buys a worst-case floor rather than better
#   typical performance. If greedy instead wins, Algorithm 1 is the weaker
#   label generator and the paper has to say so -- which would also mean the
#   training targets were suboptimal. Both are reportable; neither is
#   steered for.
#
# Cost: ~15-25 min, CPU only, no training.
# ============================================================

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from google.colab import drive
try:
    drive.mount("/content/drive", force_remount=True)
except Exception as e:
    print(f"first mount attempt failed: {e}\nretrying once...")
    drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Thesis")
OUT = ROOT / "review_response"
OUT.mkdir(parents=True, exist_ok=True)

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
from expert import (spectral_efficiency, naive_top_np, swap_refine_fast,
                    effective_spectral_efficiency, pf_assoc_with_info,
                    rates_from_assignment)

M, NB, B_RF = 3, 64, 8
FINAL_PF_ITERATIONS = 10
BOOT = 20000
RNG = np.random.default_rng(20261130)

DEPLOYMENTS = {
    "O1_28 (main)": dict(test=ROOT / "spread64_clean_uid_v3" / "test",
                         published_naive=0.9002, labels=None),
    "o1_60 (second)": dict(test=ROOT / "o1_60_clean_uid_v1" / "test",
                           published_naive=0.8935,
                           labels=ROOT / "o1_60_clean_uid_v1" / "labels"
                                  / "test_labels.npz"),
}


def kappa_of(SE):
    """Smallest positive spectral efficiency, as in Cell G3."""
    pos = SE[SE > 0]
    return max(float(pos.min()) if pos.size else 1e-12, 1e-12)


def greedy_Fm(SE, kappa, budget=B_RF):
    """Greedy maximiser of F_m, per base station.

    F_m(A) = sum_u max_{b in A u {b0}} log(s_ub/kappa), dummy b0 worth 0.
    Carrying `current` (the per-user running maximum, floored at 0 by the
    dummy) makes each marginal gain a single vectorised reduction, and is
    the same construction the proof of Theorem 1 uses.
    """
    active, trace = [], []
    for m in range(M):
        with np.errstate(divide="ignore"):
            L = np.log(np.maximum(SE[:, m, :], 1e-300) / kappa)
        current = np.zeros(SE.shape[0])        # the dummy beam
        chosen, gains = [], []
        for _ in range(budget):
            g = np.maximum(current[:, None], L).sum(0) - current.sum()
            g[chosen] = -np.inf
            b = int(np.argmax(g))
            gains.append(float(g[b]))
            chosen.append(b)
            current = np.maximum(current, L[:, b])
        # the guarantee requires diminishing gains along this chain
        assert all(gains[i] >= gains[i + 1] - 1e-9
                   for i in range(len(gains) - 1)), \
            f"greedy gains not non-increasing at BS {m}: {gains}"
        active.append(set(chosen))
        trace.append(gains)
    return active, trace


def Fm_value(SE, active, kappa):
    total = 0.0
    for m in range(M):
        with np.errstate(divide="ignore"):
            L = np.log(np.maximum(SE[:, m, sorted(active[m])], 1e-300) / kappa)
        total += float(np.maximum(L.max(axis=1), 0.0).sum())
    return total


def gm_of(SE, active, init=None):
    eff = effective_spectral_efficiency(SE, active)
    assoc, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                     initial_association=init)
    rates, _ = rates_from_assignment(eff, assoc)
    return float(np.exp(np.mean(np.log(np.maximum(rates, 1e-300)))))


def paired(a, b, label):
    d = a - b
    k = len(d)
    bs = np.array([d[RNG.integers(0, k, k)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, k))
    p = max((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean(), 1.0 / BOOT)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    print(f"  {label:34}{d.mean():+9.4f}  [{lo:+7.4f},{hi:+7.4f}]  "
          f"p={p:.5f}  d_z={dz:+6.2f}  win {100*(d>0).mean():5.1f}%")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p), dz=float(dz), win_rate=float((d > 0).mean()))


report = {}
for name, cfg in DEPLOYMENTS.items():
    files = sorted(cfg["test"].glob("g_*.npy"))
    if not files:
        print(f"\n{name}: no test groups at {cfg['test']} -- skipped")
        continue
    print("\n" + "=" * 86)
    print(f"{name}: {len(files)} held-out test groups")
    print("=" * 86)

    stored = (np.asarray(np.load(cfg["labels"])["subsets"])
              if cfg["labels"] and Path(cfg["labels"]).exists() else None)

    eta_g, eta_n, eta_t = [], [], []
    fm_g, fm_t, fm_n = [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        G = np.load(f)
        SE = spectral_efficiency(G)
        k = kappa_of(SE)

        a_naive = naive_top_np(SE, B_RF)
        a_teach = ([set(stored[i, m].tolist()) for m in range(M)]
                   if stored is not None else swap_refine_fast(SE, a_naive))
        a_greedy, _ = greedy_Fm(SE, k)

        ref = gm_of(SE, a_teach)
        eta_t.append(1.0)
        eta_n.append(gm_of(SE, a_naive) / max(ref, 1e-30))
        eta_g.append(gm_of(SE, a_greedy) / max(ref, 1e-30))
        fm_n.append(Fm_value(SE, a_naive, k))
        fm_t.append(Fm_value(SE, a_teach, k))
        fm_g.append(Fm_value(SE, a_greedy, k))
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(files)} [{time.time()-t0:.0f}s]")

    eta_g = np.array(eta_g); eta_n = np.array(eta_n)
    fm_g = np.array(fm_g); fm_t = np.array(fm_t); fm_n = np.array(fm_n)

    # ---- the check that makes the rest meaningful ----
    pub = cfg["published_naive"]
    drift = abs(eta_n.mean() - pub)
    print(f"\n  reference reproduction check")
    print(f"    naive eta recomputed here : {eta_n.mean():.4f}")
    print(f"    naive eta printed in paper: {pub:.4f}")
    print(f"    difference                : {drift:.4f}  "
          + ("OK" if drift < 0.003 else "*** TOO LARGE -- do not use the "
                                        "greedy row until this is explained ***"))

    print(f"\n  PF efficiency against the search reference")
    print(f"    naive + PF   : {eta_n.mean():.4f}")
    print(f"    greedy F_m   : {eta_g.mean():.4f}")
    print(f"    reference    : 1.0000  (the deployed teacher, by definition)")

    print(f"\n  F_m, the objective greedy actually optimises "
          f"(higher is better)")
    print(f"    naive        : {fm_n.mean():10.2f}")
    print(f"    teacher      : {fm_t.mean():10.2f}")
    print(f"    greedy       : {fm_g.mean():10.2f}")
    print(f"    greedy beats the teacher on F_m in "
          f"{100*(fm_g > fm_t).mean():.1f}% of groups")
    print("    (greedy should dominate here -- this is its own objective. If")
    print("     it does not, the implementation is wrong, not the theory.)")

    print(f"\n  paired, same groups")
    st = {}
    st["greedy_vs_naive"] = paired(eta_g, eta_n, "greedy F_m - naive")
    st["greedy_vs_reference"] = paired(eta_g, np.ones_like(eta_g),
                                       "greedy F_m - reference")

    report[name] = dict(
        groups=len(files),
        eta_naive=float(eta_n.mean()), eta_greedy=float(eta_g.mean()),
        eta_naive_published=pub, reference_drift=float(drift),
        fm_naive=float(fm_n.mean()), fm_teacher=float(fm_t.mean()),
        fm_greedy=float(fm_g.mean()),
        greedy_beats_teacher_on_fm=float((fm_g > fm_t).mean()),
        paired=st,
        per_group_eta_greedy=eta_g.tolist(),
        per_group_eta_naive=eta_n.tolist())

print("\n" + "=" * 86)
print("WHAT TO MAKE OF IT")
print("=" * 86)
for name, r in report.items():
    g, n = r["eta_greedy"], r["eta_naive"]
    print(f"\n  {name}")
    print(f"    greedy F_m reaches eta = {g:.4f}, against {n:.4f} for the")
    print(f"    naive heuristic and 1.0000 for the deployed teacher.")
    if g < 1.0:
        print(f"    The teacher outscores the guaranteed method by "
              f"{100*(1-g):.2f}% of the reference on PF efficiency, while")
        print(f"    greedy wins on F_m itself in "
              f"{100*r['greedy_beats_teacher_on_fm']:.1f}% of groups.")
        print("    That gap is the price of the surrogate: F_m is not PF")
        print("    utility, and Section IV already says the (1-1/e) bound")
        print("    does not transfer. This measures how much it does not.")
    else:
        print("    Greedy MATCHES OR BEATS the deployed teacher on PF")
        print("    efficiency. Then Algorithm 1 is the weaker label")
        print("    generator and the paper must say so, including that the")
        print("    training targets were suboptimal.")

json.dump(report, open(OUT / "R1_greedy_Fm_baseline.json", "w"), indent=2)
print(f"\nsaved: {OUT/'R1_greedy_Fm_baseline.json'}")
print("Cell R1 done")
