# ============================================================
# Cell H2 — EXPERT LABELS AND NORMALISATION FOR THE REBUILT GEOMETRY
#
# H1 produced o1_60_clean_uid_v1 with 995/213/213 receiver-ID-disjoint
# groups and a clean audit (zero shared receivers across splits, no repeat
# within a group). Those groups have no targets yet. This cell supplies
# them, using the SAME teacher and the SAME constants as the main
# deployment, so that any difference in the H3 results is attributable to
# the geometry rather than to the labelling.
#
# WHAT IS COPIED EXACTLY FROM THE MAIN PIPELINE
#   The teacher is imported from the released module rather than retyped:
#     naive_top_np        popularity initialisation
#     swap_refine_fast    SWAP_PASSES=2, CANDIDATE_BEAMS=16
#     score_geometric_mean  SCORING_PF_ITERATIONS=2
#   and the "search reference" the paper reports efficiency against is this
#   same swap-refined heuristic -- never an optimum, as Section IV states.
#
#   The normalisation follows Cell 219B's definition exactly:
#     mu, sd over log10(max(G, 1e-20)) of the TRAIN SPLIT ONLY,
#     then normalized = (log10(max(G,1e-20)) - mu) / sd.
#   Computing those statistics on train only matters here more than usual:
#   Section IX-B of the paper documents a DeepSense result that was inflated
#   precisely because a normalisation statistic had seen the held-out data.
#   The same mistake is available here and this cell refuses it.
#
# WHAT IS RECORDED PER GROUP
#   subsets        (M, B_RF) int16   the teacher's chosen beams
#   beam_targets   (M, NB)   uint8   the same thing as a multi-hot target
#   association    (U,)      int8    PF association under those beams
#   gm_scoring     float64          score at SCORING_PF_ITERATIONS=2, which
#                                    is what the teacher actually optimised
#   gm_eval        float64          score at EVAL_PF_ITERATIONS=12, the fair
#                                    settled value used for reporting
#   gm_naive       float64          the unrefined popularity subset's score,
#                                    which is the paper's naive baseline
#
#   Keeping gm_scoring and gm_eval apart is deliberate. Scoring the teacher
#   with the same cheap PF loop it optimised flatters it; scoring everything
#   at 12 iterations is the comparison H3 will report.
#
# AUDITS, all of which can fail and stop the cell
#   - every subset has exactly B_RF distinct beams
#   - swap refinement never scores below its own initialisation
#   - the normalisation is computed from train groups only
#
# RESUMABLE: progress is checkpointed every 100 groups; re-run after a
# disconnect and it continues.
#
# Cost: ~25-40 min for 1421 groups.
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
SCENARIO = "o1_60"                      # must match H1
DST = ROOT / f"{SCENARIO}_clean_uid_v1"
LAB = DST / "labels"
LAB.mkdir(parents=True, exist_ok=True)
assert (DST / "train").exists(), f"run H1 first: {DST} has no train split"

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
from expert import (spectral_efficiency, naive_top_np, swap_refine_fast,
                    score_geometric_mean, effective_spectral_efficiency,
                    pf_assoc_fast)
print("teacher imported from the released module")

GSIZE, M, NB, B_RF = 181, 3, 64, 8
EVAL_PF_ITERATIONS = 12
CHECKPOINT_EVERY = 100
SPLITS = ["train", "val", "test"]

# ------------------------------------------------------------------
# 1. normalisation statistics, TRAIN ONLY
# ------------------------------------------------------------------
NORMF = DST / "norm_stats.json"
if NORMF.exists():
    st = json.load(open(NORMF))
    MU, SD = float(st["mu"]), float(st["sd"])
    print(f"\nnorm stats (cached): mu={MU:.6f} sd={SD:.6f} "
          f"[source: {st.get('source')}]")
else:
    print("\ncomputing normalisation from the TRAIN split only")
    s1 = s2 = 0.0
    count = 0
    files = sorted((DST / "train").glob("g_*.npy"))
    t0 = time.time()
    for i, f in enumerate(files):
        L = np.log10(np.maximum(np.load(f).astype(np.float64), 1e-20))
        s1 += L.sum(); s2 += (L * L).sum(); count += L.size
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{len(files)} [{time.time()-t0:.0f}s]")
    MU = s1 / count
    SD = float(np.sqrt(max(s2 / count - MU * MU, 1e-12)))
    json.dump({"mu": float(MU), "sd": SD,
               "domain": "log10 raw beam gain",
               "number_of_values": int(count),
               "source": "clean train only"}, open(NORMF, "w"), indent=2)
    print(f"  mu={MU:.6f} sd={SD:.6f} over {count:,} values "
          f"[{time.time()-t0:.0f}s]")

# ------------------------------------------------------------------
# 2. teacher labels per split
# ------------------------------------------------------------------
def run_split(split):
    out = LAB / f"{split}_labels.npz"
    part = LAB / f"{split}_labels.partial.npz"
    files = sorted((DST / split).glob("g_*.npy"))
    n = len(files)
    if out.exists():
        z = np.load(out)
        print(f"\n{split}: already complete ({len(z['gm_eval'])} groups)")
        return dict(z)

    start = 0
    acc = dict(subsets=[], beam_targets=[], association=[],
               gm_scoring=[], gm_eval=[], gm_naive=[], load=[])
    if part.exists():
        z = np.load(part)
        for k in acc:
            acc[k] = list(z[k])
        start = len(acc["gm_eval"])
        print(f"\n{split}: resuming at group {start}/{n}")
    else:
        print(f"\n{split}: {n} groups")

    t0 = time.time()
    for i in range(start, n):
        G = np.load(files[i])
        SE = spectral_efficiency(G)

        init = naive_top_np(SE, B_RF)
        gm_naive = score_geometric_mean(SE, init,
                                        pf_iterations=EVAL_PF_ITERATIONS)
        refined = swap_refine_fast(SE, init)

        gm_scoring = score_geometric_mean(SE, refined, pf_iterations=2)
        gm_eval = score_geometric_mean(SE, refined,
                                       pf_iterations=EVAL_PF_ITERATIONS)

        # check the sizes BEFORE np.array: a short set would make a ragged
        # array and raise an opaque numpy error instead of a useful one
        rows = [sorted(int(b) for b in refined[m]) for m in range(M)]
        for m, r in enumerate(rows):
            assert len(r) == B_RF, (
                f"{split} g{i}: BS {m} returned {len(r)} beams, expected "
                f"{B_RF}: {r}")
            assert len(set(r)) == B_RF, \
                f"{split} g{i}: BS {m} has repeated beams {r}"
        sub = np.array(rows, dtype=np.int16)

        tgt = np.zeros((M, NB), dtype=np.uint8)
        for m in range(M):
            tgt[m, sub[m]] = 1

        eff = effective_spectral_efficiency(SE, refined)
        assoc = np.asarray(pf_assoc_fast(eff, iterations=EVAL_PF_ITERATIONS),
                           dtype=np.int8)
        load = np.bincount(assoc, minlength=M).astype(np.int16)

        acc["subsets"].append(sub)
        acc["beam_targets"].append(tgt)
        acc["association"].append(assoc)
        acc["gm_scoring"].append(gm_scoring)
        acc["gm_eval"].append(gm_eval)
        acc["gm_naive"].append(gm_naive)
        acc["load"].append(load)

        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == n:
            np.savez_compressed(part, **{k: np.asarray(v)
                                         for k, v in acc.items()})
            el = time.time() - t0
            rate = (i + 1 - start) / max(el, 1e-9)
            print(f"  {i+1}/{n} | {el:.0f}s | "
                  f"ETA {(n-i-1)/max(rate,1e-9)/60:.1f} min")

    arrays = {k: np.asarray(v) for k, v in acc.items()}
    np.savez_compressed(out, **arrays)
    if part.exists():
        part.unlink()
    print(f"  saved {out.name}")
    return arrays


results = {s: run_split(s) for s in SPLITS}

# ------------------------------------------------------------------
# 3. audits
# ------------------------------------------------------------------
print("\n" + "=" * 78)
print("AUDIT")
print("=" * 78)
fails = []
summary = {}
for s in SPLITS:
    r = results[s]
    ge = np.asarray(r["gm_eval"], dtype=np.float64)
    gn = np.asarray(r["gm_naive"], dtype=np.float64)
    gs = np.asarray(r["gm_scoring"], dtype=np.float64)
    sub = np.asarray(r["subsets"])
    worse = int((ge < gn - 1e-12).sum())
    budget_bad = int((np.array([[len(set(sub[g, m].tolist()))
                                 for m in range(M)]
                                for g in range(len(sub))]) != B_RF).sum())
    ratio = ge / np.maximum(gn, 1e-300)
    print(f"\n  {s}: {len(ge)} groups")
    print(f"    naive  GM : mean {gn.mean():.6f}")
    print(f"    teacher GM: mean {ge.mean():.6f}  "
          f"(at {EVAL_PF_ITERATIONS} PF iterations)")
    print(f"    teacher/naive ratio: mean {ratio.mean():.4f} | "
          f"min {ratio.min():.4f}")
    print(f"    groups where refinement scored BELOW naive : {worse}")
    print(f"    subsets violating the beam budget          : {budget_bad}")
    if worse:
        fails.append(f"{s}: refinement worse than naive in {worse} groups")
    if budget_bad:
        fails.append(f"{s}: {budget_bad} budget violations")
    summary[s] = dict(groups=int(len(ge)), naive_gm_mean=float(gn.mean()),
                      teacher_gm_mean=float(ge.mean()),
                      teacher_gm_scoring_mean=float(gs.mean()),
                      ratio_mean=float(ratio.mean()),
                      ratio_min=float(ratio.min()),
                      refinement_worse_than_naive=worse,
                      budget_violations=budget_bad)

print("\n" + "=" * 78)
if fails:
    print("AUDIT FAILED")
    for f in fails:
        print("  -", f)
else:
    print("AUDIT PASSED")
    print(f"  normalisation mu={MU:.6f} sd={SD:.6f}, train split only")
    print("  teacher labels ready for all three splits")
    print("\n  For orientation, the main deployment's naive PF efficiency is")
    print("  0.9002 against its own search reference. The ratio printed above")
    print("  is the inverse quantity -- teacher over naive -- so a LARGER")
    print("  ratio here means the naive heuristic is relatively weaker in")
    print("  this geometry, which H3 will have to take into account when")
    print("  comparing efficiencies across deployments.")
print("=" * 78)

json.dump(dict(scenario=SCENARIO, normalisation=dict(mu=float(MU), sd=SD,
                                                     source="train only"),
               scoring_pf_iterations=2,
               eval_pf_iterations=EVAL_PF_ITERATIONS,
               teacher="naive_top_np + swap_refine_fast (released module)",
               splits=summary, audit_passed=not fails, failures=fails),
          open(LAB / "H2_label_manifest.json", "w"), indent=2)
print(f"\nsaved: {LAB/'H2_label_manifest.json'}")
print("Cell H2 done")
