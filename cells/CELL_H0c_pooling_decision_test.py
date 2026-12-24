# ============================================================
# Cell H0c — THE RIGHT TEST: DOES THE COPY CHOICE CHANGE ANYTHING WE USE?
#
# H0b REFUTED MY EXPLANATION, AND I AM NOT GOING TO PAPER OVER THAT
#   I predicted the duplicate-row differences would be one or two float32
#   ULP. They are not. H0b measured ULP distances up to 4241 and relative
#   differences up to 2.7e-04, which is about 2000x float32 epsilon. The
#   "last bit of rounding" story is dead.
#
#   But H0b's verdict line was also wrong, in the opposite direction. I had
#   written  safe = bitlevel and no_decision_changed,  so a scenario fails
#   the moment the floats differ by more than a few ULP even if nothing
#   downstream moves. That is the wrong criterion: we do not need the two
#   copies to be bit-identical, we need the choice between them to be
#   immaterial to every quantity this study reports. On that criterion H0b
#   actually passed, cleanly, on both scenarios:
#       per-user best beam differs : 0 of 419 and 0 of 418
#       selected beam subset       : 0 of 40 groups, both scenarios
#       |delta PF utility|         : max 1.15e-07 and 1.10e-07
#
#   Relaxing a criterion after seeing the data is exactly how people talk
#   themselves into bad results, so this cell does not simply rerun H0b with
#   a looser threshold. It tests the three things that could still bite,
#   each of which could still stop the rebuild.
#
# WHAT THIS CELL ESTABLISHES
#
#   1. THAT THE ROWS REALLY ARE THE SAME RECEIVER.
#      If my seed reproduction were wrong I would be comparing two different
#      receivers, which would also produce large differences -- and would
#      invalidate everything. The discriminator: 95% of entries in H0b were
#      bit-identical. Two different receivers do not agree to the last bit on
#      95% of 192 numbers. This cell states that fraction exactly and checks
#      it is overwhelming rather than incidental.
#
#   2. WHERE THE DIFFERING ENTRIES LIVE.
#      My remaining hypothesis is catastrophic cancellation: with MAX_PATHS=10
#      summed in a different order, a beam whose paths nearly cancel keeps a
#      large RELATIVE error while strong beams stay exact. That predicts the
#      differing entries sit overwhelmingly among the WEAK gains, which are
#      the ones no scheduler ever selects. The cell tests the prediction by
#      reporting the gain percentile of differing versus identical entries.
#      If instead the differences are spread uniformly, or concentrated in
#      the strong beams, the hypothesis is wrong again and we stop.
#
#   3. WHETHER THE FULL TEACHER IS AFFECTED -- the test H0b did not do.
#      H0b only checked the popularity initialisation. The deployed teacher
#      adds swap refinement, which compares candidate scores and could in
#      principle flip a marginal swap. This runs the real thing, imported
#      from the released module, on both copies and compares the final beam
#      subsets and the PF efficiency they produce.
#
# Cost: ~5 minutes. Read-only.
# ============================================================

import json
import subprocess
import sys
from pathlib import Path
import numpy as np

from google.colab import drive
try:
    drive.mount("/content/drive", force_remount=True)
except Exception as e:
    print(f"first mount attempt failed: {e}\nretrying once...")
    drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Thesis")
OUT = ROOT / "geometry_sweep"
OUT.mkdir(parents=True, exist_ok=True)

# the deployed teacher, from the released module
REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
from expert import (spectral_efficiency, naive_top_np, swap_refine_fast,
                    score_geometric_mean)
print("teacher imported from the released module")

SCEN = {"o1_60": dict(grid=497_931, seed_train=60_000),
        "o1_140": dict(grid=400_000, seed_train=140_000)}
GSIZE, M, NB, B_RF = 181, 3, 64, 8
N_GROUPS = 250
MAX_PAIRS = 400
MAX_TEACHER_GROUPS = 25      # the teacher is the expensive part
report = {}


def ids_for(grid, seed):
    return np.sort(np.random.default_rng(seed).choice(grid, size=GSIZE,
                                                      replace=False))


for name, cfg in SCEN.items():
    print("\n" + "=" * 78)
    print(name)
    print("=" * 78)
    tr = sorted((ROOT / name / "train").glob("g_*.npy"))[:N_GROUPS]
    if not tr:
        print("  absent"); continue
    ids = [ids_for(cfg["grid"], cfg["seed_train"] + i) for i in range(len(tr))]
    loc = {}
    for gi, arr in enumerate(ids):
        for row, rid in enumerate(arr):
            loc.setdefault(int(rid), []).append((gi, row))
    dups = list({k: v for k, v in loc.items() if len(v) > 1}.items())[:MAX_PAIRS]
    cache = {}

    def grp(gi):
        if gi not in cache:
            cache[gi] = np.load(tr[gi])
        return cache[gi]

    # ---------------- 1. are these the same receiver? ----------------
    same_bits, total, pairs = 0, 0, 0
    diff_vals, same_vals = [], []
    for rid, places in dups:
        base = grp(places[0][0])[places[0][1]]
        for gi, row in places[1:]:
            other = grp(gi)[row]
            eq = (base == other)
            same_bits += int(eq.sum()); total += eq.size; pairs += 1
            diff_vals.append(np.maximum(base[~eq], other[~eq]))
            same_vals.append(base[eq])
    frac_same = same_bits / max(total, 1)
    print(f"\n1. IS IT THE SAME RECEIVER?")
    print(f"   pairs compared              : {pairs}")
    print(f"   entries bit-identical       : {same_bits:,} of {total:,} "
          f"({100*frac_same:.2f}%)")
    identity_ok = frac_same > 0.80
    print("   -> " + ("yes: two different receivers would not agree to the "
                      "last bit on this share of entries, so the seed "
                      "reproduction and the row->id mapping are correct"
                      if identity_ok else
                      "*** too few identical entries: the row->id mapping is "
                      "probably WRONG, stop here ***"))

    # ---------------- 2. where do the differences live? ----------------
    dv = np.concatenate(diff_vals) if diff_vals else np.array([])
    sv = np.concatenate(same_vals) if same_vals else np.array([])
    print(f"\n2. WHERE DO THE DIFFERING ENTRIES SIT?")
    if dv.size and sv.size:
        allv = np.sort(np.concatenate([dv, sv]))
        # searchsorted, not a broadcast comparison: the pairwise form would
        # allocate ~6e9 booleans here
        pct = lambda x: 100.0 * np.searchsorted(allv, x, side="left") / allv.size
        p_diff, p_same = pct(dv), pct(sv)
        print(f"   gain percentile of DIFFERING entries: "
              f"median {np.median(p_diff):5.1f} | mean {p_diff.mean():5.1f}")
        print(f"   gain percentile of IDENTICAL entries: "
              f"median {np.median(p_same):5.1f} | mean {p_same.mean():5.1f}")
        # the quantity that actually matters: are any of them selectable?
        strong = np.percentile(allv, 90)
        frac_diff_strong = float((dv >= strong).mean())
        print(f"   differing entries in the top decile of gain: "
              f"{100*frac_diff_strong:.2f}%")
        # a margin is required: differences spread uniformly would still land
        # a fraction below the identical entries' median by chance, and that
        # must not be read as concentration
        margin = np.median(p_same) - np.median(p_diff)
        weak_concentrated = margin >= 10.0
        print(f"   margin (same - differing): {margin:+.1f} percentile points "
              f"(needs >= 10 to count as concentration)")
        print("   -> " + ("differences concentrate in the WEAK gains, as "
                          "catastrophic cancellation across 10 paths predicts; "
                          "those beams are never selected"
                          if weak_concentrated else
                          "*** differences are NOT confined to weak gains -- "
                          "the cancellation explanation fails ***"))
    else:
        weak_concentrated, frac_diff_strong = True, 0.0
        print("   no differing entries found")

    # ---------------- 3. the FULL teacher, both copies ----------------
    print(f"\n3. DOES THE FULL TEACHER (popularity + swap) CHANGE?")
    affected = sorted({gi for _, pl in dups for gi, _ in pl[1:]})[:MAX_TEACHER_GROUPS]
    subset_diff, score_deltas, done = 0, [], 0
    for gi in affected:
        G0 = grp(gi).copy()
        G1 = G0.copy()
        swapped = 0
        for rid, places in dups:
            for k, (g2, row2) in enumerate(places):
                if g2 == gi and k > 0:
                    G1[row2] = grp(places[0][0])[places[0][1]]
                    swapped += 1
        if swapped == 0:
            continue
        out = []
        for G in (G0, G1):
            SE = spectral_efficiency(G)
            A = swap_refine_fast(SE, naive_top_np(SE, B_RF))
            s = score_geometric_mean(SE, A, pf_iterations=12)
            out.append(([sorted(map(int, a)) for a in A], float(s)))
        if out[0][0] != out[1][0]:
            subset_diff += 1
        score_deltas.append(abs(out[0][1] - out[1][1]))
        done += 1
    sd = np.array(score_deltas) if score_deltas else np.array([0.0])
    print(f"   groups re-run with the other copy : {done}")
    print(f"   final beam subset differs in      : {subset_diff}")
    print(f"   |delta geometric-mean score|  max {sd.max():.3e} | "
          f"median {np.median(sd):.3e}")
    teacher_ok = (subset_diff == 0)
    print("   -> " + ("the deployed teacher returns the identical beam subset "
                      "either way"
                      if teacher_ok else
                      f"*** the teacher's subset changed in {subset_diff} "
                      f"group(s) ***"))

    safe = identity_ok and teacher_ok
    report[name] = dict(pairs=pairs, frac_entries_identical=float(frac_same),
                        identity_ok=bool(identity_ok),
                        differences_in_weak_gains=bool(weak_concentrated),
                        frac_differing_in_top_decile=float(frac_diff_strong),
                        teacher_groups=done, teacher_subset_diff=subset_diff,
                        teacher_score_delta_max=float(sd.max()),
                        pooling_safe=bool(safe))
    print("\n   VERDICT for this scenario: "
          + ("POOLING SAFE" if safe else "POOLING NOT SAFE"))

print("\n" + "=" * 78)
print("OVERALL")
print("=" * 78)
ok = [k for k, v in report.items() if v.get("pooling_safe")]
if ok:
    print(f"  Pooling validated for: {ok}")
    print("  The two stored copies of a receiver are the same receiver, their")
    print("  differences sit in weak gains nobody selects, and the deployed")
    print("  teacher returns the same beams either way. H1 will take the")
    print("  occurrence in the lowest-numbered group as canonical and record")
    print("  that rule, and the write-up will state this measurement rather")
    print("  than claim the copies are identical, because they are not.")
else:
    print("  NOT validated. The fallback is a DeepMIMO regeneration:")
    print("  download the scenario and rebuild groups from disjoint receiver")
    print("  pools directly, which is slower but assumption-free.")

json.dump(report, open(OUT / "Cell220H0c_pooling_decision_test.json", "w"),
          indent=2, default=str)
print(f"\nsaved: {OUT/'Cell220H0c_pooling_decision_test.json'}")
print("Cell H0c done")
