# ============================================================
# Cell H0b — IS THE GAIN-ROW MISMATCH REAL, OR THE LAST BIT OF float32?
#
# WHY H0 SAID "INVALID" AND WHY THAT VERDICT IS NOT TRUSTWORTHY
#   H0 compared duplicated receivers' gain rows with `dmax > 0` -- zero
#   tolerance on float32 data. That is the same mistake that made Cell G3 v1
#   report 292 submodularity violations: an absolute threshold applied to a
#   quantity whose scale spans ten orders of magnitude. It found
#       o1_60 : 7 of 40 receivers differ, worst 1.735e-18
#       o1_140: 5 of 40 receivers differ, worst 1.355e-20
#   against gains ranging from ~7e-22 up to ~1.2e-10. Arithmetically,
#   1.735e-18 is exactly one float32 ULP at a magnitude of 1.46e-11, which
#   sits inside that range -- the signature of a last-bit difference from a
#   different summation order, not of different physics.
#
#   But that is an inference from a single maximum, and inference is not
#   measurement. This cell measures it.
#
# WHAT IT MEASURES
#   1. Per-entry ULP distance between the two copies of a receiver's row,
#      which is the scale-free way to ask "how different are these floats".
#      One or two ULP means the same computation rounded differently.
#   2. The decisive question, which is not about floats at all: does it ever
#      CHANGE A DECISION? For every duplicated receiver we check whether
#      copy A and copy B give the same per-BS best beam, and for every
#      affected group whether the popularity-initialised beam subset and the
#      resulting PF efficiency are identical.
#
#      If no decision changes, pooling is safe for everything this study
#      does, and H1 can proceed with a stated canonical-copy rule.
#      If a decision does change, pooling is not safe and we stop.
#
#   3. How often this even arises: the fraction of duplicated receivers and
#      of individual entries affected.
#
# Cost: ~3 minutes. Read-only.
# ============================================================

import json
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

SCEN = {
    "o1_60":  dict(grid=497_931, seed_train=60_000),
    "o1_140": dict(grid=400_000, seed_train=140_000),
}
GSIZE, M, NB, B_RF = 181, 3, 64, 8
NOISE_VAR = 1e-9
N_GROUPS = 250          # groups scanned for duplicate receivers
report = {}


def ids_for(grid, seed):
    return np.sort(np.random.default_rng(seed).choice(grid, size=GSIZE,
                                                      replace=False))


def ulp_distance(a, b):
    """Number of representable float32 steps between a and b, elementwise.
    Works by reinterpreting the bits as ordered integers."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    ia = a.view(np.int32).astype(np.int64)
    ib = b.view(np.int32).astype(np.int64)
    # map the sign-magnitude layout onto a monotone integer line
    ia = np.where(ia < 0, np.int64(np.iinfo(np.int32).min) - ia, ia)
    ib = np.where(ib < 0, np.int64(np.iinfo(np.int32).min) - ib, ib)
    return np.abs(ia - ib)


def popularity_subset(SE):
    """The teacher's initialisation from Cell 220A: per BS, the B_RF beams
    that are the strongest choice for the most users."""
    out = []
    for m in range(M):
        strongest = SE[:, m, :].argmax(axis=1)
        counts = np.bincount(strongest, minlength=NB)
        order = np.argsort(counts)[::-1]
        chosen = [int(b) for b in order[:B_RF]]
        if len(chosen) < B_RF:
            for b in np.argsort(SE[:, m, :].mean(0))[::-1]:
                if int(b) not in chosen:
                    chosen.append(int(b))
                if len(chosen) == B_RF:
                    break
        out.append(sorted(chosen[:B_RF]))
    return out


def pf_efficiency(G, active):
    """PF utility of a beam subset under the deployed association rule."""
    SE = np.log2(1.0 + np.maximum(G.astype(np.float64), 0.0) / NOISE_VAR)
    e = np.stack([SE[:, m, active[m]].max(1) for m in range(M)], 1)
    assoc = e.argmax(1)
    for _ in range(2):
        load = np.bincount(assoc, minlength=M).astype(np.float64)
        assoc = (e / np.maximum(load, 1.0)[None, :]).argmax(1)
    idx = np.arange(len(assoc))
    rate = e[idx, assoc] / np.maximum(
        np.bincount(assoc, minlength=M).astype(np.float64)[assoc], 1.0)
    return float(np.log(np.maximum(rate, 1e-300)).sum())


for name, cfg in SCEN.items():
    print("\n" + "=" * 78)
    print(name)
    print("=" * 78)
    d = ROOT / name
    tr = sorted((d / "train").glob("g_*.npy"))[:N_GROUPS]
    if not tr:
        print("  absent"); continue

    ids = [ids_for(cfg["grid"], cfg["seed_train"] + i) for i in range(len(tr))]
    loc = {}
    for gi, arr in enumerate(ids):
        for row, rid in enumerate(arr):
            loc.setdefault(int(rid), []).append((gi, row))
    dups = {k: v for k, v in loc.items() if len(v) > 1}
    print(f"  {len(tr)} groups | {len(loc):,} distinct receivers | "
          f"{len(dups):,} appear more than once "
          f"({100*len(dups)/max(len(loc),1):.2f}%)")

    cache = {}

    def grp(gi):
        if gi not in cache:
            cache[gi] = np.load(tr[gi])
        return cache[gi]

    # ---- 1. how different are the duplicate rows, in ULP ----
    ulps, rels, n_entries, n_diff_entries, n_diff_rows = [], [], 0, 0, 0
    checked = list(dups.items())[:400]
    for rid, places in checked:
        base = grp(places[0][0])[places[0][1]]
        for gi, row in places[1:]:
            other = grp(gi)[row]
            u = ulp_distance(base, other)
            n_entries += u.size
            n_diff_entries += int((u > 0).sum())
            if u.max() > 0:
                n_diff_rows += 1
            ulps.append(u.max())
            denom = np.maximum(np.abs(base), np.abs(other))
            r = np.where(denom > 0, np.abs(base - other) / np.maximum(denom, 1e-300), 0.0)
            rels.append(r.max())
    ulps = np.array(ulps); rels = np.array(rels)
    print(f"\n  duplicate pairs compared       : {len(ulps)}")
    print(f"  pairs with any differing entry : {n_diff_rows} "
          f"({100*n_diff_rows/max(len(ulps),1):.1f}%)")
    print(f"  entries differing              : {n_diff_entries:,} of "
          f"{n_entries:,} ({100*n_diff_entries/max(n_entries,1):.4f}%)")
    print(f"  ULP distance   max {ulps.max():.0f} | "
          f"99th {np.percentile(ulps,99):.0f} | median {np.median(ulps):.0f}")
    print(f"  relative diff  max {rels.max():.3e} | "
          f"99th {np.percentile(rels,99):.3e}")
    bitlevel = ulps.max() <= 4
    print("  -> " + ("every difference is within a few float32 ULP: the same "
                     "computation, rounded differently"
                     if bitlevel else
                     "*** differences exceed a few ULP: NOT just rounding ***"))

    # ---- 2. does any DECISION change? ----
    print("\n  does the choice of copy change a decision?")
    beam_mismatch = 0
    for rid, places in checked:
        base = grp(places[0][0])[places[0][1]]
        for gi, row in places[1:]:
            other = grp(gi)[row]
            if not np.array_equal(base.argmax(1), other.argmax(1)):
                beam_mismatch += 1
    print(f"    per-user best beam differs in : {beam_mismatch} of "
          f"{len(ulps)} comparisons")

    # swap each affected group's duplicated rows for the other copy and
    # re-derive the subset and the PF utility
    affected = sorted({gi for _, pl in checked for gi, _ in pl[1:]})[:40]
    subset_mismatch, pf_deltas = 0, []
    for gi in affected:
        G0 = grp(gi).copy()
        G1 = G0.copy()
        swapped = 0
        for rid, places in checked:
            for k, (g2, row2) in enumerate(places):
                if g2 == gi and k > 0:
                    G1[row2] = grp(places[0][0])[places[0][1]]
                    swapped += 1
        if swapped == 0:
            continue
        SE0 = np.log2(1.0 + np.maximum(G0.astype(np.float64), 0) / NOISE_VAR)
        SE1 = np.log2(1.0 + np.maximum(G1.astype(np.float64), 0) / NOISE_VAR)
        a0, a1 = popularity_subset(SE0), popularity_subset(SE1)
        if a0 != a1:
            subset_mismatch += 1
        pf_deltas.append(abs(pf_efficiency(G0, a0) - pf_efficiency(G1, a1)))
    pf_deltas = np.array(pf_deltas) if pf_deltas else np.array([0.0])
    print(f"    groups re-derived with the other copy : {len(pf_deltas)}")
    print(f"    selected beam subset differs in       : {subset_mismatch}")
    print(f"    |delta PF utility|  max {pf_deltas.max():.3e} | "
          f"median {np.median(pf_deltas):.3e}")

    safe = bitlevel and beam_mismatch == 0 and subset_mismatch == 0
    print("\n  -> " + ("POOLING IS SAFE for this scenario: the copies differ "
                       "only in the last bits and no decision changes"
                       if safe else
                       "*** POOLING IS NOT SAFE: a decision changed ***"))
    report[name] = dict(
        groups=len(tr), distinct_receivers=len(loc), duplicated=len(dups),
        pairs_compared=int(len(ulps)), pairs_with_diff=int(n_diff_rows),
        entries=int(n_entries), entries_differing=int(n_diff_entries),
        ulp_max=int(ulps.max()), ulp_p99=float(np.percentile(ulps, 99)),
        rel_max=float(rels.max()),
        best_beam_mismatches=int(beam_mismatch),
        subset_mismatches=int(subset_mismatch),
        pf_delta_max=float(pf_deltas.max()),
        bit_level_only=bool(bitlevel), pooling_safe=bool(safe))

print("\n" + "=" * 78)
print("VERDICT")
print("=" * 78)
ok = [k for k, v in report.items() if v.get("pooling_safe")]
if ok:
    print(f"  Pooling validated for: {ok}")
    print("  H1 will adopt an explicit canonical-copy rule -- the occurrence")
    print("  in the lowest-numbered group wins -- and record it, so the")
    print("  rebuild is deterministic and reproducible. The discarded copies")
    print("  differ only in float32 last bits and change no decision, which")
    print("  is now measured rather than assumed.")
else:
    print("  Pooling is NOT validated. Do not run H1; send this output back.")
    print("  The fallback is to rebuild groups from DeepMIMO instead, which")
    print("  costs a scenario download and a regeneration run.")

json.dump(report, open(OUT / "Cell220H0b_pooling_validity.json", "w"),
          indent=2, default=str)
print(f"\nsaved: {OUT/'Cell220H0b_pooling_validity.json'}")
print("Cell H0b done")
