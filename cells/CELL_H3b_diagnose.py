# ============================================================
# Cell H3b — ARE THE TWO BASELINES ACTUALLY USABLE?
#
# H3 finished all 12 runs, and the headline replicated: turning message
# passing OFF scored HIGHER than the full model on validation
# (0.9602 +/- 0.0015 against 0.9578 +/- 0.0006), reproducing Section VIII-B
# in a second, independently rebuilt geometry.
#
# Two things in that same output are not safe to report yet, and this cell
# tests both before any of it reaches the test split.
#
# PROBLEM 1 -- THE CNN NEVER CONVERGED
#   All three CNN seeds ran to epoch 40 WITHOUT early stopping, and their
#   validation curves were still climbing at the cap (seed 11 ended
#   0.8943 -> 0.8963 -> 0.8996). MAX_EPOCHS=40 was chosen in Cell 220B for
#   2000 training groups; this rebuild has 995, and the CNN is evidently
#   still learning. Reporting 0.8893 as "the CNN's result" would be
#   reporting an interrupted run. This cell measures how much it was still
#   improving, so the extension in H3c can be sized rather than guessed.
#
# PROBLEM 2 -- THE MLP LOOKS COLLAPSED
#   Its validation efficiency sat at exactly 0.8464 for epoch after epoch
#   and across seeds, with a seed spread of 0.0001 against the main study's
#   0.0020. That pattern usually means the network has stopped using its
#   input and emits one fixed beam subset for every group. If so, the MLP is
#   not a capacity-matched baseline here, it is a constant predictor, and
#   saying "the MLP reaches 0.8465" would be misleading.
#
# THE TEST
#   For each model's best checkpoint: how many DISTINCT beam subsets does it
#   produce across the 213 validation groups? A healthy model produces many.
#   A collapsed one produces one. The cell also reports how often the
#   argmax-predicted association varies, and compares every model against
#   the naive popularity heuristic, which is the thing a collapsed model
#   would be unable to beat.
#
# Cost: 2-3 minutes. Read-only, no training.
# ============================================================

import json
import subprocess
import sys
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
LAB, RUNS = DST / "labels", DST / "runs"

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM
from expert import (spectral_efficiency, naive_top_np,
                    effective_spectral_efficiency, pf_assoc_with_info,
                    rates_from_assignment)

M, NB, B_RF = 3, 64, 8
FINAL_PF_ITERATIONS = 10
SEEDS = [11, 22, 33]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])

BUILD = {
    "Proposed": lambda: RM.JointDecGATv14Batch(normalization_sd=SD),
    "NoMsg":    lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                  normalization_sd=SD),
    "MLP":      lambda: RM.MatchedPooledMLP(),
    "CNN":      lambda: RM.MatchedCNN2D(),
}

files = sorted((DST / "val").glob("g_*.npy"))
G = np.stack([np.load(f) for f in files])
X = torch.from_numpy(((np.log10(np.maximum(G, 1e-20)) - MU) / SD
                      ).astype(np.float32))
SE = [spectral_efficiency(g) for g in G]
sub_ref = np.asarray(np.load(LAB / "val_labels.npz")["subsets"])
print(f"validation: {len(files)} groups on {DEVICE}")


def gm_of(se, active, init=None):
    eff = effective_spectral_efficiency(se, active)
    assoc, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                     initial_association=init)
    rates, _ = rates_from_assignment(eff, assoc)
    return float(np.exp(np.mean(np.log(np.maximum(rates, 1e-300)))))


REF = np.array([gm_of(SE[i], [set(sub_ref[i, m].tolist()) for m in range(M)])
                for i in range(len(SE))])

# the naive heuristic, for reference: a collapsed model cannot beat it
NAIVE = np.array([gm_of(SE[i], naive_top_np(SE[i], B_RF))
                  for i in range(len(SE))]) / REF
print(f"naive popularity heuristic: eta = {NAIVE.mean():.4f}")

report = {}
print("\n" + "=" * 86)
print(f"{'model':10}{'seed':>6}{'eta':>9}{'distinct subsets':>19}"
      f"{'distinct assoc':>17}{'verdict':>14}")
print("=" * 86)
for name in BUILD:
    rows = []
    for seed in SEEDS:
        ck = RUNS / f"{name}_seed{seed}_best.pt"
        if not ck.exists():
            print(f"{name:10}{seed:6}  missing checkpoint"); continue
        model = BUILD[name]().to(DEVICE).eval()
        model.load_state_dict(torch.load(ck, map_location=DEVICE,
                                         weights_only=False)["model"])
        sel_all, init_all = [], []
        with torch.no_grad():
            for s in range(0, len(X), 32):
                bl, al = model(X[s:s + 32].to(DEVICE))
                sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
                init_all.append(al.argmax(-1).cpu().numpy())
        sel = np.concatenate(sel_all); init = np.concatenate(init_all)

        # tuple(tuple(...)), not tuple(list(...)): a tuple of lists is
        # unhashable, and sorting inside each BS makes beam ORDER irrelevant
        # so that a reshuffled identical subset still counts as identical
        keys = {tuple(tuple(sorted(sel[i, m].tolist())) for m in range(M))
                for i in range(len(sel))}
        akeys = {init[i].tobytes() for i in range(len(init))}
        eta = np.mean([gm_of(SE[i], [set(sel[i, m].tolist())
                                     for m in range(M)], init[i]) / REF[i]
                       for i in range(len(sel))])
        collapsed = len(keys) == 1
        verdict = ("COLLAPSED" if collapsed
                   else "degenerate" if len(keys) < 0.05 * len(sel)
                   else "ok")
        print(f"{name:10}{seed:6}{eta:9.4f}{len(keys):12}/{len(sel):<6}"
              f"{len(akeys):12}/{len(init):<4}{verdict:>14}")
        rows.append(dict(seed=seed, eta=float(eta),
                         distinct_subsets=int(len(keys)),
                         distinct_associations=int(len(akeys)),
                         collapsed=bool(collapsed)))
    report[name] = rows

# ---- how far from converged was each model when H3 stopped? ----
print("\n" + "=" * 86)
print("WAS TRAINING FINISHED?")
print("=" * 86)
conv = {}
for name in BUILD:
    info = []
    for seed in SEEDS:
        f = RUNS / f"{name}_seed{seed}_done.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        h = d["history"]
        last5 = [e["val_eta"] for e in h[-5:]]
        slope = (last5[-1] - last5[0]) / max(len(last5) - 1, 1)
        hit_cap = d["epochs_run"] >= 40 and d["best_epoch"] >= 39
        info.append(dict(seed=seed, epochs=d["epochs_run"],
                         best_epoch=d["best_epoch"],
                         best=d["best_val_eta"],
                         slope_per_epoch=float(slope), hit_cap=bool(hit_cap)))
        print(f"  {name:10} seed{seed}: {d['epochs_run']:2} epochs, best at "
              f"{d['best_epoch']:2}, still improving "
              f"{slope:+.5f}/epoch over the last 5"
              + ("   <-- STOPPED AT THE CAP" if hit_cap else ""))
    conv[name] = info

print("\n" + "=" * 86)
print("WHAT THIS MEANS")
print("=" * 86)
collapsed_models = [n for n, rows in report.items()
                    if rows and all(r["collapsed"] for r in rows)]
capped = [n for n, info in conv.items() if info and all(i["hit_cap"]
                                                        for i in info)]
if collapsed_models:
    print(f"  COLLAPSED (one subset for every group): {collapsed_models}")
    print("  Such a model is a constant predictor, not a baseline. It must be")
    print("  reported as having failed to train on this geometry, or")
    print("  retrained with a changed recipe -- and if the recipe changes for")
    print("  one model it is no longer matched, which has to be disclosed.")
else:
    print("  No model collapsed to a single subset.")
if capped:
    print(f"\n  STOPPED AT THE EPOCH CAP while still improving: {capped}")
    print("  These runs are interrupted, not converged. H3c will extend them")
    print("  under the same recipe until they early-stop on their own. Until")
    print("  then their numbers are a lower bound and must not be compared")
    print("  against the converged models.")
else:
    print("\n  Every model early-stopped on its own: training is finished.")

print(f"\n  For orientation, the naive heuristic scores {NAIVE.mean():.4f} on")
print("  this split. Any learned model below that is not learning anything")
print("  useful about this geometry.")

json.dump(dict(scenario=SCENARIO, naive_eta=float(NAIVE.mean()),
               per_model=report, convergence=conv,
               collapsed=collapsed_models, hit_cap=capped),
          open(RUNS / "H3b_diagnostics.json", "w"), indent=2)
print(f"\nsaved: {RUNS/'H3b_diagnostics.json'}")
print("Cell H3b done")
