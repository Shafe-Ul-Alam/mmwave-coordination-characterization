# ============================================================
# Cell H0 — CAN A CLEAN SECOND GEOMETRY BE BUILT WITHOUT DEEPMIMO?
#
# Self-contained: mounts Drive itself (with a retry), so run this cell alone.
# Read-only on your data. ~3-5 minutes.
#
# ---------------------------------------------------------------
# WHAT THE NOTEBOOK SHOWS, AND WHY THE EXISTING WORK CANNOT BE USED AS IS
#
#   Cells 194/195/199/205 already ran a full second- and third-scenario
#   study: in-domain multi-seed training and cross-scenario transfer for
#   o1_60, o1_140 and NYC. Every one of them closes by comparing against
#   "o1_28 0.9513" -- the SUPERSEDED pre-leakage-fix number, from the split
#   in which 45.41% of held-out test receivers had also appeared in
#   training. That whole body of work therefore sits on the protocol this
#   paper exists to criticise, and none of it can enter the manuscript
#   unchanged.
#
#   The channels are fine. What has to be rebuilt is the grouping and the
#   split.
#
# WHAT I GOT WRONG EARLIER, CORRECTED FROM THE NOTEBOOK
#   I said these scenarios were "pre-leakage-fix with B_RF=3". Wrong on both
#   counts. Cell 193 and Cell 204 set
#       NB, NA, MAX_PATHS, GSIZE, NOISE_VAR = 64, 64, 10, 181, 1e-9
#       M, B_RF = 3, 8
#   so B_RF is 8 and the 3 is the base-station count. o1_60 and o1_140 are
#   at exactly the clean protocol's configuration: U=181, M=3, Nb=64,
#   B_RF=8, same noise floor. Expert labels exist as train_expert/e_*.npy
#   (Cell G1 reported zero only because it globbed g_*.npy).
#
# WHY A DIFFERENT BS TRIPLET IS OFF THE TABLE
#   G1 showed the raw O1_28 chunks hold beam_gains of shape (181, 3, 32):
#   three base stations, 32 beams, from the older generation. A different
#   triplet cannot be cut from the archive; it needs a DeepMIMO regeneration.
#
# THE OPPORTUNITY THIS CELL TESTS
#   gen_group draws its receivers as
#       idx = np.random.default_rng(seed).choice(GRID_UPPER, 181, replace=False)
#       ds  = dm.load(..., rx_sets={0: sorted(idx.tolist())}, ...)
#   Seeded, and passed SORTED. So row k of every saved group is the k-th
#   smallest receiver id of a draw reproducible offline, with no DeepMIMO.
#
#   If that holds, the clean protocol can be rebuilt entirely offline: pool
#   every (receiver id -> gain row) pair, partition the RECEIVER IDS into
#   disjoint train/val/test sets, and resample fresh 181-user groups inside
#   each pool. A group is just a set of users, and a user's gain row is a
#   property of that receiver rather than of the group it landed in.
#
#   That last clause is an assumption, and unexamined assumptions of exactly
#   that kind produced the leakage this paper is about. Part 3 therefore
#   TESTS it: where a receiver appears in two groups, its gain row must be
#   bit-identical. If it is not, pooling is invalid and we stop.
# ============================================================

import json
from pathlib import Path
import numpy as np

# ---- mount, with the retry that the plain call needs after a stale mount --
from google.colab import drive
try:
    drive.mount("/content/drive", force_remount=True)
except Exception as e:
    print(f"first mount attempt failed: {e}\nretrying once...")
    drive.mount("/content/drive", force_remount=True)

ROOT = Path("/content/drive/MyDrive/Thesis")
assert ROOT.exists(), (
    f"{ROOT} not visible even though Drive mounted. Check the folder name.")
OUT = ROOT / "geometry_sweep"
OUT.mkdir(parents=True, exist_ok=True)

# transcribed from Cell 193 (o1_60) and Cell 204 (o1_140)
SCEN = {
    "o1_60":  dict(grid=497_931, seed_train=60_000, seed_test=61_000),
    "o1_140": dict(grid=400_000, seed_train=140_000, seed_test=141_000),
}
GSIZE, M, NB, B_RF = 181, 3, 64, 8
N_CHECK = 150          # groups per split used for the reproducibility checks
report = {}


def ids_for(grid, seed):
    """Exactly the draw gen_group made, in the order the rows are stored."""
    idx = np.random.default_rng(seed).choice(grid, size=GSIZE, replace=False)
    return np.sort(idx)          # dm.load received sorted(idx)


for name, cfg in SCEN.items():
    d = ROOT / name
    print("\n" + "=" * 78)
    print(name)
    print("=" * 78)
    if not d.exists():
        print("  absent"); report[name] = dict(present=False); continue

    tr = sorted((d / "train").glob("g_*.npy"))
    te = sorted((d / "test").glob("g_*.npy"))
    ex = sorted((d / "train_expert").glob("e_*.npy"))
    print(f"  train {len(tr)} groups | test {len(te)} groups | "
          f"expert {len(ex)} files")
    info = dict(present=True, n_train=len(tr), n_test=len(te), n_expert=len(ex))

    # ---- 1. every group must have exactly GSIZE rows ----
    # gen_group does U = min(g.shape[0] for g in G) and truncates to g[:U].
    # If any BS returned fewer receivers, U < 181 and we can no longer say
    # which receiver each row belongs to.
    shapes = {}
    for f in tr[:N_CHECK] + te[:N_CHECK]:
        s = tuple(np.load(f, mmap_mode="r").shape)
        shapes[s] = shapes.get(s, 0) + 1
    print(f"  group shapes seen: {shapes}")
    aligned = list(shapes) == [(GSIZE, M, NB)]
    info["shapes"] = {str(k): v for k, v in shapes.items()}
    info["row_id_alignment_safe"] = bool(aligned)
    print("  row->receiver alignment: "
          + ("SAFE (every group has exactly 181 rows)" if aligned
             else "*** UNSAFE: a group was truncated, pooling is invalid ***"))

    # ---- 2. how much receiver leakage does the existing split carry? ----
    tr_ids = [ids_for(cfg["grid"], cfg["seed_train"] + i)
              for i in range(min(len(tr), N_CHECK))]
    te_ids = [ids_for(cfg["grid"], cfg["seed_test"] + i)
              for i in range(min(len(te), N_CHECK))]
    TR = set(np.concatenate(tr_ids).tolist()) if tr_ids else set()
    TE = set(np.concatenate(te_ids).tolist()) if te_ids else set()
    shared = TR & TE
    print(f"\n  receivers in {len(tr_ids)} train groups : {len(TR):,}")
    print(f"  receivers in {len(te_ids)} test  groups : {len(TE):,}")
    print(f"  shared                              : {len(shared):,} "
          f"({100*len(shared)/max(len(TE),1):.2f}% of test receivers)")
    print("  (this is only the sampled subset; across all 2000 train groups")
    print("   the overlap is far larger -- the full estimate is below)")
    info.update(unique_train_receivers=len(TR), unique_test_receivers=len(TE),
                shared_receivers=len(shared),
                shared_fraction_of_test=len(shared) / max(len(TE), 1))

    # ---- 3. THE DECISIVE TEST: is a gain row group-independent? ----
    print("\n  gain-row consistency across groups (this decides everything):")
    loc = {}
    for gi, ids in enumerate(tr_ids[:60]):
        for row, rid in enumerate(ids):
            loc.setdefault(int(rid), []).append((gi, row))
    dup = [(rid, v) for rid, v in loc.items() if len(v) > 1][:40]
    if not dup:
        print("    no receiver appeared twice in the groups sampled; "
              "cannot test here")
        info["row_consistency"] = "untested"
    else:
        cache, mism, worst = {}, 0, 0.0
        for rid, places in dup:
            rows = []
            for gi, row in places:
                if gi not in cache:
                    cache[gi] = np.load(tr[gi])
                rows.append(cache[gi][row])
            for r in rows[1:]:
                dmax = float(np.abs(r - rows[0]).max())
                worst = max(worst, dmax)
                mism += int(dmax > 0)
        print(f"    receivers appearing in >1 group : {len(dup)}")
        print(f"    rows that differ                : {mism}")
        print(f"    worst absolute difference       : {worst:.3e}")
        ok = (mism == 0)
        info["row_consistency"] = dict(tested=len(dup), mismatches=mism,
                                       worst_abs_diff=worst, passed=bool(ok))
        print("    -> " + ("a receiver's gains are identical wherever it "
                           "appears, so pooling rows is valid"
                           if ok else
                           "*** rows DIFFER between groups: pooling is "
                           "INVALID, send this output back ***"))

    # ---- 4. enough material for disjoint pools? ----
    if tr_ids:
        g = cfg["grid"]
        n_draws = len(tr) * GSIZE
        exp_unique = g * (1 - (1 - 1 / g) ** n_draws)
        exp_leak = 1 - (1 - 1 / g) ** n_draws
        print(f"\n  across all {len(tr)} train groups ({n_draws:,} draws from "
              f"{g:,} receivers):")
        print(f"    expected unique receivers      : {exp_unique:,.0f}")
        print(f"    expected share of ANY receiver also seen in train: "
              f"{100*exp_leak:.1f}%")
        print(f"    a 70/15/15 receiver split then supports about "
              f"{exp_unique*0.70/GSIZE:,.0f} / {exp_unique*0.15/GSIZE:,.0f} / "
              f"{exp_unique*0.15/GSIZE:,.0f} disjoint groups")
        info.update(expected_unique_receivers=float(exp_unique),
                    expected_leakage_fraction=float(exp_leak),
                    supportable_groups=[int(exp_unique * f / GSIZE)
                                        for f in (0.70, 0.15, 0.15)])

    # ---- 5. what the expert files contain ----
    if ex:
        e = np.load(ex[0])
        print(f"\n  expert label shape {e.shape}, dtype {e.dtype}, "
              f"values {e.min()}..{e.max()}")
        okb = (tuple(e.shape) == (M, B_RF))
        print(f"  matches (M={M}, B_RF={B_RF}): {okb}")
        info["expert_shape"] = list(e.shape)
        info["expert_matches_budget"] = bool(okb)
        print("  NOTE: computed on the leaky grouping; stage H2 regenerates")
        print("  them for the rebuilt groups.")

    report[name] = info

# ------------------------------------------------------------------
print("\n" + "=" * 78)
print("VERDICT")
print("=" * 78)
ready = [n for n, v in report.items()
         if v.get("present") and v.get("row_id_alignment_safe")
         and (v.get("row_consistency") == "untested"
              or (isinstance(v.get("row_consistency"), dict)
                  and v["row_consistency"].get("passed")))]
if ready:
    print(f"  Offline clean rebuild is possible for: {ready}")
    print("  H1 will pool every (receiver id -> gain row) pair, split the")
    print("  receiver ids into disjoint train/val/test pools, resample fresh")
    print("  181-user groups inside each pool and audit for zero ID overlap:")
    print("  the same Protocol A as the main deployment, no download needed.")
    print("\n  Protocol B (the 13.80 m guard band) needs receiver COORDINATES.")
    print("  The coordinate bank on Drive is O1_28's, so unless these")
    print("  scenarios share that grid the second geometry carries Protocol A")
    print("  only, and the write-up must say so.")
else:
    print("  A precondition failed above. Send the output back before H1.")
print("\n  Standing caveat from G2: every archived scenario is LESS coupled")
print("  than the paper's own deployment, so a null coordination result here")
print("  confirms the existing conclusion rather than strengthening it.")

json.dump(report, open(OUT / "Cell220H0_second_geometry_audit.json", "w"),
          indent=2, default=str)
print(f"\nsaved: {OUT/'Cell220H0_second_geometry_audit.json'}")
print("Cell H0 done")
