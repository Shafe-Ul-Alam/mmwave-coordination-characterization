# ============================================================
# Cell H1 — A LEAKAGE-FREE SPLIT FOR THE SECOND GEOMETRY
#
# WHAT H0/H0b/H0c ESTABLISHED, AND THE ONE THING THEY DID NOT
#   - o1_60 and o1_140 are at the clean protocol's exact configuration:
#     U=181, M=3, Nb=64, B_RF=8, NOISE_VAR=1e-9.
#   - Their receiver draws are seeded and were passed to DeepMIMO sorted, so
#     row k of every saved group is a receiver we can name offline.
#   - Their existing split leaks badly: across all 2000 train groups an
#     expected 51.7% (o1_60) and 59.5% (o1_140) of receivers recur, which is
#     worse than the 45.41% that forced the main deployment's rebuild.
#   - Where a receiver appears twice, the two stored copies are NOT
#     bit-identical (relative differences up to 2.7e-04), but the deployed
#     teacher returns the identical beam subset either way and the
#     geometric-mean score moves by at most 1.9e-14.
#
#   What they did NOT establish is my explanation for those differences. I
#   predicted they would concentrate in weak, cancellation-prone gains, and
#   set a 10-percentile-point margin before looking. o1_140 cleared it
#   (+13.0); o1_60 did not (+9.4), and 4.7% of the differing entries sit in
#   the top decile of gain. So the mechanism is unsettled. It does not block
#   this stage, because the rebuild only needs the CHOICE of copy to be
#   immaterial, which is measured. The paper will say exactly that.
#
# WHAT THIS CELL BUILDS
#   The same Protocol A the main deployment uses, applied offline:
#     1. pool every (receiver id -> gain row) pair across all saved groups;
#        canonical copy = the occurrence in the lowest-numbered group, a
#        rule fixed here and recorded in the manifest
#     2. partition the RECEIVER IDS -- not the groups -- into disjoint
#        train/val/test pools, 70/15/15, under a fixed seed
#     3. re-form groups of 181 INSIDE each pool, consuming each receiver
#        exactly once, so no receiver appears in two groups at all
#     4. audit: zero id overlap between splits, no repeated receiver within
#        a group, and every group of the declared shape
#
#   Step 3 is stricter than the original generation, which drew each group
#   independently and so repeated receivers even within a split. Being
#   stricter is free here and removes a confound, so we take it.
#
# WHAT THIS CELL DOES NOT BUILD
#   Protocol B, the 13.80 m guard band, needs receiver COORDINATES. The
#   coordinate bank on Drive is O1_28's. Unless these scenarios share that
#   receiver grid, the second geometry carries Protocol A only, and the
#   write-up has to say so. This cell checks whether the ids overlap the
#   bank and reports the answer rather than assuming either way.
#
# RESUMABLE: the pooled receiver bank is written once as a single .npz. Re-run
# the cell after a disconnect and it reuses it.
#
# Cost: 30-60 min the first time: ~2060 reads plus ~1400 writes to Drive,
# which is the bottleneck, not the arithmetic. Re-running after a
# disconnect reuses the bank and skips group files that already exist.
# ============================================================

import json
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

# ---- choose the scenario here -------------------------------------------
SCENARIO = "o1_60"          # "o1_60" or "o1_140"
# -------------------------------------------------------------------------

CFG = {
    "o1_60":  dict(grid=497_931, seed_train=60_000, seed_test=61_000),
    "o1_140": dict(grid=400_000, seed_train=140_000, seed_test=141_000),
}[SCENARIO]

SRC = ROOT / SCENARIO
DST = ROOT / f"{SCENARIO}_clean_uid_v1"
BANKF = DST / "receiver_bank.npz"
for sub in ["train", "val", "test", "manifest"]:
    (DST / sub).mkdir(parents=True, exist_ok=True)

GSIZE, M, NB, B_RF = 181, 3, 64, 8
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SPLIT_SEED = 20261127
GROUP_SEED = 20261128

print(f"scenario : {SCENARIO}")
print(f"source   : {SRC}")
print(f"output   : {DST}")


def ids_for(seed):
    return np.sort(np.random.default_rng(seed).choice(
        CFG["grid"], size=GSIZE, replace=False))


# ------------------------------------------------------------------
# 1. pool every (receiver id -> gain row), canonical = lowest group number
# ------------------------------------------------------------------
if BANKF.exists():
    z = np.load(BANKF)
    bank_ids, bank_rows = z["ids"], z["rows"]
    print(f"\nreusing pooled bank: {len(bank_ids):,} receivers")
else:
    files = [("train", p) for p in sorted((SRC / "train").glob("g_*.npy"))] \
          + [("test",  p) for p in sorted((SRC / "test").glob("g_*.npy"))]
    print(f"\npooling {len(files)} source groups "
          f"(first run only; this is the slow part)")
    seen = {}
    t0 = time.time()
    for gi, (split, p) in enumerate(files):
        i = int(p.stem.split("_")[1])
        seed = (CFG["seed_train"] if split == "train" else CFG["seed_test"]) + i
        rid = ids_for(seed)
        G = np.load(p)
        if G.shape != (GSIZE, M, NB):
            print(f"  SKIP {p.name}: shape {G.shape} breaks row->id alignment")
            continue
        for row in range(GSIZE):
            k = int(rid[row])
            if k not in seen:                 # canonical: first occurrence,
                seen[k] = G[row]              # files are read in sorted order
        if (gi + 1) % 250 == 0:
            print(f"  {gi+1}/{len(files)} | {len(seen):,} receivers "
                  f"| {time.time()-t0:.0f}s")
    bank_ids = np.array(sorted(seen), dtype=np.int64)
    bank_rows = np.stack([seen[int(k)] for k in bank_ids]).astype(np.float32)
    np.savez_compressed(BANKF, ids=bank_ids, rows=bank_rows,
                        canonical_rule="first occurrence in sorted file order")
    print(f"  pooled {len(bank_ids):,} unique receivers [{time.time()-t0:.0f}s]")
    del seen

assert len(bank_ids) == len(np.unique(bank_ids)), "duplicate ids in the bank"
assert bank_rows.shape[1:] == (M, NB), f"bad bank row shape {bank_rows.shape}"

# ------------------------------------------------------------------
# 2. partition RECEIVER IDS into disjoint pools
# ------------------------------------------------------------------
rng = np.random.default_rng(SPLIT_SEED)
perm = rng.permutation(len(bank_ids))
n = len(perm)
n_tr = int(SPLIT_FRACTIONS[0] * n)
n_va = int(SPLIT_FRACTIONS[1] * n)
pool = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va],
        "test": perm[n_tr + n_va:]}
print("\nreceiver pools (disjoint by construction):")
for k, v in pool.items():
    print(f"  {k:5} {len(v):8,} receivers -> {len(v)//GSIZE:5,} groups of {GSIZE}")

# ------------------------------------------------------------------
# 3. re-form groups inside each pool, each receiver used exactly once
# ------------------------------------------------------------------
grng = np.random.default_rng(GROUP_SEED)
manifest = {}
for split, idxs in pool.items():
    order = grng.permutation(idxs)
    n_groups = len(order) // GSIZE
    gids = np.zeros((n_groups, GSIZE), dtype=np.int64)
    t0 = time.time()
    written = 0
    for g in range(n_groups):
        sel = order[g * GSIZE:(g + 1) * GSIZE]
        sel = sel[np.argsort(bank_ids[sel])]          # stable, sorted by id
        gids[g] = bank_ids[sel]
        outp = DST / split / f"g_{g:04d}.npy"
        if not outp.exists():
            np.save(outp, bank_rows[sel])
            written += 1
        if (g + 1) % 200 == 0:
            print(f"  {split}: {g+1}/{n_groups} [{time.time()-t0:.0f}s]")
    np.save(DST / "manifest" / f"{split}_group_user_ids.npy", gids)
    manifest[split] = gids
    print(f"  {split}: {n_groups} groups ({written} newly written) "
          f"[{time.time()-t0:.0f}s]")

# ------------------------------------------------------------------
# 4. audit
# ------------------------------------------------------------------
print("\n" + "=" * 78)
print("LEAKAGE AUDIT")
print("=" * 78)
sets = {k: set(v.ravel().tolist()) for k, v in manifest.items()}
fails = []
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    inter = sets[a] & sets[b]
    print(f"  {a:5} ∩ {b:5} : {len(inter)} shared receivers")
    if inter:
        fails.append(f"{a}/{b} share {len(inter)} receivers")
for k, v in manifest.items():
    rep = sum(1 for row in v if len(set(row.tolist())) != GSIZE)
    print(f"  {k:5} groups with a repeated receiver : {rep}")
    if rep:
        fails.append(f"{k} has {rep} groups with repeats")
    f0 = DST / k / "g_0000.npy"
    if f0.exists():
        s = np.load(f0).shape
        print(f"  {k:5} group shape : {s}")
        if s != (GSIZE, M, NB):
            fails.append(f"{k} group shape {s}")

# does the O1_28 coordinate bank cover these receivers? decides Protocol B
cb = sorted(ROOT.rglob("receiver_coordinate_bank*.npz"))
if cb:
    z = np.load(cb[0], allow_pickle=True)
    bank_scen = str(z["scenario"]) if "scenario" in z else "?"
    cov = np.isin(bank_ids[:20000], z["receiver_ids"]).mean()
    print(f"\n  coordinate bank: {cb[0].name}  scenario={bank_scen}")
    print(f"  share of this scenario's receivers found in it: {100*cov:.1f}%")
    protocol_b = bool(cov > 0.99 and bank_scen.lower().startswith("o1_28")
                      and SCENARIO.startswith("o1"))
    print("  -> " + ("ids overlap, but the bank is O1_28's grid; whether the "
                     "coordinates transfer must be confirmed before using "
                     "Protocol B here" if cov > 0.99 else
                     "ids do not match the bank: Protocol A only, and the "
                     "paper must say so"))
else:
    cov, protocol_b = 0.0, False
    print("\n  no coordinate bank found: Protocol A only")

print("\n" + "=" * 78)
if fails:
    print("AUDIT FAILED")
    for f in fails:
        print("  -", f)
else:
    print("AUDIT PASSED — the split is receiver-ID disjoint")
    print(f"  {len(manifest['train'])} train / {len(manifest['val'])} val / "
          f"{len(manifest['test'])} test groups")
    print("  Next: H2 regenerates expert labels on these groups with the")
    print("  deployed teacher, then H3 trains and evaluates.")
print("=" * 78)

json.dump(dict(scenario=SCENARIO, source=str(SRC), output=str(DST),
               unique_receivers=int(len(bank_ids)),
               split_fractions=list(SPLIT_FRACTIONS),
               split_seed=SPLIT_SEED, group_seed=GROUP_SEED,
               canonical_copy_rule="first occurrence in sorted file order",
               groups={k: int(len(v)) for k, v in manifest.items()},
               receivers={k: int(len(v)) for k, v in pool.items()},
               coordinate_bank_coverage=float(cov),
               protocol_b_possible=bool(protocol_b),
               audit_passed=not fails, audit_failures=fails,
               note=("copies of a receiver differ by up to 2.7e-04 relative; "
                     "the teacher's beam subset is unchanged by the choice "
                     "(measured in H0c)")),
          open(DST / "manifest" / "H1_split_manifest.json", "w"), indent=2)
print(f"\nsaved: {DST/'manifest'/'H1_split_manifest.json'}")
print("Cell H1 done")
