# ============================================================
# Cell G1 — SECOND-GEOMETRY FEASIBILITY PROBE
#
# Purpose
#   The reviewer asks for a stated range of validity: does the coordination
#   conclusion survive a different deployment geometry? Answering that needs
#   either (a) a different BS triplet in O1_28, which varies inter-site
#   distance directly, or (b) a different scenario entirely.
#
#   Which is possible depends on what the archived data actually contains,
#   and that cannot be determined without opening it. This cell opens it and
#   reports. It computes nothing that goes in the paper; it tells us which
#   pipeline to write.
#
# Cost: ~2 minutes. Reads only. Writes nothing.
# ============================================================

import json
from pathlib import Path
import numpy as np

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/Thesis")


def describe_npz(path, label, max_keys=12):
    try:
        with np.load(path, allow_pickle=True) as z:
            keys = list(z.keys())
            print(f"\n  {label}")
            print(f"    file : {path.name}  ({path.stat().st_size/1e6:.1f} MB)")
            print(f"    keys : {keys[:max_keys]}{' ...' if len(keys) > max_keys else ''}")
            for k in keys[:max_keys]:
                a = z[k]
                shp = getattr(a, "shape", None)
                dt = getattr(a, "dtype", None)
                extra = ""
                if shp and len(shp) and a.size and np.issubdtype(a.dtype, np.number):
                    flat = np.asarray(a).ravel()
                    extra = f"  min {np.nanmin(flat):.3e}  max {np.nanmax(flat):.3e}"
                print(f"      {k:28} shape {str(shp):22} {str(dt):10}{extra}")
            return keys
    except Exception as e:
        print(f"\n  {label}\n    could not read {path.name}: {e}")
        return []


print("=" * 78)
print("1. THE COMPACT RECEIVER BANK THE CLEAN PROTOCOL WAS BUILT FROM")
print("=" * 78)
bank = ROOT / "spread64_spatial_preflight_v1" / "receiver_coordinate_bank_v1.npz"
if bank.exists():
    describe_npz(bank, "receiver_coordinate_bank_v1.npz")
else:
    print("  not found at", bank)

print("\n" + "=" * 78)
print("2. RAW O1_28 CHUNKS — do they carry MORE THAN 3 BASE STATIONS?")
print("=" * 78)
print("   (this decides whether a different BS triplet is possible at all)")
chunks = sorted((ROOT / "o1_28_full_chunked" / "chunks").glob("*.npz"))
print(f"\n  {len(chunks)} chunk files found")
if chunks:
    keys = describe_npz(chunks[0], "first chunk")
    # the decisive question
    with np.load(chunks[0], allow_pickle=True) as z:
        for k in z.keys():
            a = z[k]
            if hasattr(a, "shape") and a.ndim >= 2:
                print(f"\n    -> '{k}' has shape {a.shape}")
                if a.ndim == 3:
                    print(f"       interpreting as (users, BS, beams): "
                          f"{a.shape[1]} BS, {a.shape[2]} beams")
                    if a.shape[1] > 3:
                        print("       *** MORE THAN 3 BS: a different triplet IS possible ***")
                    else:
                        print("       only 3 BS stored: a different triplet needs regeneration")

print("\n" + "=" * 78)
print("3. OTHER SCENARIOS ALREADY ON DRIVE")
print("=" * 78)
for name in ["o1_60", "o1_140", "nyc_28", "nyc_28f", "o1_28b_blockage"]:
    d = ROOT / name
    if not d.exists():
        print(f"\n  {name:18} absent")
        continue
    subs = [p.name for p in d.iterdir() if p.is_dir()]
    ng = {s: len(list((d / s).glob("g_*.npy"))) for s in subs if (d / s).is_dir()}
    print(f"\n  {name:18} subdirs {subs}")
    print(f"  {'':18} groups  {ng}")
    g = sorted(d.glob("*/g_*.npy"))
    if g:
        arr = np.load(g[0])
        print(f"  {'':18} group shape {arr.shape}  "
              f"-> U={arr.shape[0]}, M={arr.shape[1]}, Nb={arr.shape[2]}")
        print(f"  {'':18} gain range {arr.min():.3e} .. {arr.max():.3e}")

print("\n" + "=" * 78)
print("4. WHAT THE CLEAN PROTOCOL USES, FOR COMPARISON")
print("=" * 78)
clean = sorted((ROOT / "spread64_clean_uid_v3" / "test").glob("g_*.npy"))
if clean:
    arr = np.load(clean[0])
    print(f"  clean test group shape {arr.shape} -> U={arr.shape[0]}, "
          f"M={arr.shape[1]}, Nb={arr.shape[2]}")
    print(f"  gain range {arr.min():.3e} .. {arr.max():.3e}")
    print(f"  groups: {len(clean)}")

print("\n" + "=" * 78)
print("READ THIS")
print("=" * 78)
print("""  Send the whole output back. It determines which of three designs is
  feasible, in decreasing order of scientific value:

    A. Different BS triplet in O1_28 (same environment, different inter-site
       distance). Isolates geometry exactly, which is what the reviewer asked
       for. Possible only if section 2 shows more than 3 BS stored.

    B. A second scenario (o1_60 / o1_140 / nyc_28) rebuilt under the CLEAN
       protocol. Those folders exist but were built pre-leakage-fix with
       B_RF=3, so their groups cannot be reused directly -- the receivers
       would have to be re-split and expert labels regenerated.

    C. Regenerate from DeepMIMO with a chosen BS geometry. Most work, most
       control, needs the raw scenario download.""")
print("\nCell G1 done")
