# ============================================================
# Cell G3b — DOES THE DATA ACTUALLY CONTAIN ZERO GAINS?
#
# Section IV states, as the justification for the floor kappa, that "the
# ray-traced gains include zeros". Cell G3 v2 printed 0.00% zero entries in
# test group 0, which contradicts it for at least that group. The sentence
# decides how Theorem 1's hypothesis must be repaired, so it has to be
# checked rather than assumed:
#
#   - if zeros DO occur, then min s = 0 and the printed hypothesis
#     "0 < kappa <= min s" is unsatisfiable; it must be deleted (G3 v2 showed
#     the result holds for arbitrary kappa > 0, so nothing is lost)
#   - if zeros do NOT occur, the hypothesis is satisfiable after all, and the
#     sentence claiming otherwise is simply wrong and must be corrected
#
# Either way the paper changes. This cell says which way.
#
# Cost: well under a minute. Reads only, writes one JSON.
# ============================================================

import json
from pathlib import Path
import numpy as np

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/Thesis/spread64_clean_uid_v3")
Q1 = ROOT / "q1_data"
Q1.mkdir(parents=True, exist_ok=True)

out = {}
for split in ["train", "val", "test"]:
    d = ROOT / split
    files = sorted(d.glob("g_*.npy"))
    if not files:
        print(f"{split:6}: no group files at {d}")
        continue

    n_tot = n_zero = n_neg = n_nonfinite = 0
    min_pos = np.inf
    files_with_zero = 0
    for f in files:
        g = np.load(f).astype(np.float64)
        n_tot += g.size
        z = int((g == 0).sum())
        n_zero += z
        files_with_zero += int(z > 0)
        n_neg += int((g < 0).sum())
        n_nonfinite += int((~np.isfinite(g)).sum())
        pos = g[g > 0]
        if pos.size:
            min_pos = min(min_pos, float(pos.min()))

    # the quantity the theorem's hypothesis is about
    s_min_pos = np.log2(1.0 + min_pos / 1e-9)
    out[split] = dict(groups=len(files), entries=int(n_tot),
                      zeros=int(n_zero),
                      zero_fraction=n_zero / max(n_tot, 1),
                      groups_containing_a_zero=files_with_zero,
                      negatives=int(n_neg), nonfinite=int(n_nonfinite),
                      min_positive_gain=float(min_pos),
                      min_positive_s=float(s_min_pos))
    print(f"{split:6}: {len(files):5} groups, {n_tot:12,} entries | "
          f"zeros {n_zero:10,} ({100*n_zero/max(n_tot,1):7.4f}%) in "
          f"{files_with_zero} group(s) | min positive gain {min_pos:.3e} "
          f"-> min positive s {s_min_pos:.4f}")
    if n_neg or n_nonfinite:
        print(f"        WARNING negatives {n_neg}, non-finite {n_nonfinite}")

total_zeros = sum(v["zeros"] for v in out.values())
print("\n" + "=" * 74)
if total_zeros > 0:
    print(f"ZEROS PRESENT ({total_zeros:,} entries).")
    print("  -> min s = 0 exactly, so '0 < kappa <= min s' is UNSATISFIABLE.")
    print("     Sec. IV's justification sentence is correct and the")
    print("     hypothesis must be dropped in favour of 'any kappa > 0',")
    print("     which Cell G3 v2 verified.")
else:
    print("NO ZEROS ANYWHERE.")
    print("  -> min s > 0, so the printed hypothesis IS satisfiable, and the")
    print("     sentence 'the ray-traced gains include zeros' is FALSE and")
    print("     must be removed. The floor is still needed for normalisation")
    print("     and non-negativity, which is a separate and valid reason.")
    print("     The hypothesis is still worth weakening to 'any kappa > 0'")
    print("     on the strength of G3 v2, but it stops being a correctness")
    print("     bug and becomes a strengthening.")
print("=" * 74)

json.dump(out, open(Q1 / "Cell220G3b_zero_gain_audit.json", "w"), indent=2)
print(f"\nsaved: {Q1/'Cell220G3b_zero_gain_audit.json'}")
print("Cell G3b done")
