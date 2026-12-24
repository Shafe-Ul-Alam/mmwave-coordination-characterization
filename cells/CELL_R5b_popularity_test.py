# ============================================================
# Cell R5b — THE POPULARITY-MESSAGE VARIANT ON THE HELD-OUT TEST SPLIT
#
# R5 trained it and reported validation. Validation selected the
# checkpoints, so it cannot also be the number we report. This scores the
# saved checkpoints on the 213 held-out test groups, beside the three models
# already there, with the paired statistics the paper uses everywhere else.
#
# WHAT R5 SUGGESTED, AND WHAT THIS HAS TO CONFIRM OR OVERTURN
#   On validation the popularity message landed on the no-message ablation
#   (0.9605 against 0.9601, inside a seed spread of 0.0011) and did not
#   approach the centralized CNN (0.9628). It did beat hidden-state
#   messaging (0.9574). If that survives on test, the answer to Question 7
#   is: a targeted, association-relevant message at 1/905 of the bandwidth
#   does no better than sending nothing, and the gap to the centralized
#   model is not a message-content problem.
#
#   The comparison that decides it is PopHist minus NoMsg. A confidence
#   interval containing zero is the finding; an interval excluding zero in
#   either direction changes what Section VIII says about messaging.
#
# Cost: 3-5 minutes. No training.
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
OUT = ROOT / "review_response"
OUT.mkdir(parents=True, exist_ok=True)

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM
from expert import (spectral_efficiency, effective_spectral_efficiency,
                    pf_assoc_with_info, rates_from_assignment)

M, NB, B_RF = 3, 64, 8
FINAL_PF_ITERATIONS = 10
SEEDS = [11, 22, 33]
BOOT = 20000
RNG = np.random.default_rng(20261203)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])


class PopHistGNN(RM.JointDecGATv14Ablation):
    def _beam_features(self, normalized_input, power, overlap):
        f = super()._beam_features(normalized_input, power, overlap)
        pop = f[..., 0]
        total = pop.sum(dim=1, keepdim=True)
        neighbour = (total - pop) / max(M - 1, 1)
        return torch.cat([f, neighbour.unsqueeze(-1)], dim=-1)


SPECS = {
    "Proposed": (DST / "runs_long",
                 lambda: RM.JointDecGATv14Batch(normalization_sd=SD)),
    "NoMsg":    (DST / "runs_long",
                 lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                   normalization_sd=SD)),
    "CNN":      (DST / "runs_long", lambda: RM.MatchedCNN2D()),
    "PopHist":  (DST / "runs_pophist",
                 lambda: PopHistGNN(use_message_passing=False,
                                    number_of_features=8,
                                    normalization_sd=SD)),
}
CKPT_NAME = {"PopHist": "PopHist_seed{}_best.pt"}

files = sorted((DST / "test").glob("g_*.npy"))
G = np.stack([np.load(f) for f in files])
SE = [spectral_efficiency(g) for g in G]
X = torch.from_numpy(((np.log10(np.maximum(G, 1e-20)) - MU) / SD
                      ).astype(np.float32))
stored = np.asarray(np.load(DST / "labels" / "test_labels.npz")["subsets"])
n = len(files)
print(f"device {DEVICE} | {n} held-out test groups")


def gm_of(se, active, init=None):
    eff = effective_spectral_efficiency(se, active)
    a, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                 initial_association=init)
    r, _ = rates_from_assignment(eff, a)
    return float(np.exp(np.mean(np.log(np.maximum(r, 1e-300)))))


REF = np.array([gm_of(SE[i], [set(stored[i, m].tolist()) for m in range(M)])
                for i in range(n)])

per_group, summary = {}, {}
for name, (rundir, make) in SPECS.items():
    etas = []
    for seed in SEEDS:
        ck = rundir / CKPT_NAME.get(name, name + "_seed{}_best.pt").format(seed)
        if not ck.exists():
            continue
        model = make().to(DEVICE).eval()
        model.load_state_dict(torch.load(ck, map_location=DEVICE,
                                         weights_only=False)["model"])
        sel_all, init_all = [], []
        with torch.no_grad():
            for s in range(0, n, 32):
                bl, al = model(X[s:s + 32].to(DEVICE))
                sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
                init_all.append(al.argmax(-1).cpu().numpy())
        sel = np.concatenate(sel_all); init = np.concatenate(init_all)
        etas.append(np.array([
            gm_of(SE[i], [set(sel[i, m].tolist()) for m in range(M)], init[i])
            / max(REF[i], 1e-30) for i in range(n)]))
    if not etas:
        print(f"  {name}: no checkpoints, skipped"); continue
    per_group[name] = np.mean(etas, axis=0)
    summary[name] = dict(eta=float(per_group[name].mean()),
                         sd=float(np.std([e.mean() for e in etas], ddof=1))
                         if len(etas) > 1 else 0.0, seeds=len(etas))
    print(f"  {name:9} {summary[name]['eta']:.4f} "
          f"+/- {summary[name]['sd']:.4f}  ({len(etas)} seeds)")


def paired(a, b, label):
    d = a - b
    k = len(d)
    bs = np.array([d[RNG.integers(0, k, k)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, k))
    p = max((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean(), 1.0 / BOOT)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    print(f"  {label:26}{d.mean():+9.4f}  [{lo:+7.4f},{hi:+7.4f}]  "
          f"p={p:.5f}  d_z={dz:+6.2f}  win {100*(d>0).mean():5.1f}%")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p), dz=float(dz), win_rate=float((d > 0).mean()))

print("\n" + "=" * 84)
print("PAIRED, SAME 213 GROUPS, SEEDS AVERAGED PER GROUP")
print("=" * 84)
stats = {}
for a, b in [("PopHist", "NoMsg"), ("PopHist", "Proposed"),
             ("PopHist", "CNN")]:
    if a in per_group and b in per_group:
        stats[f"{a}_vs_{b}"] = paired(per_group[a], per_group[b], f"{a} - {b}")

print("\n" + "=" * 84)
print("ANSWER TO QUESTION 7")
print("=" * 84)
k = stats.get("PopHist_vs_NoMsg")
if k:
    lo, hi = k["ci"]
    if lo <= 0 <= hi:
        print("  A targeted, association-relevant message at 512 B per BS per")
        print("  decision performs the same as sending NOTHING: the interval")
        print(f"  [{lo:+.4f},{hi:+.4f}] contains zero.")
    elif lo > 0:
        print("  The targeted message HELPS where hidden states did not.")
        print("  Section VIII's negative result must be narrowed to the")
        print("  hidden-state family.")
    else:
        print("  The targeted message HURTS, like hidden states did.")
c = stats.get("PopHist_vs_CNN")
if c:
    print(f"\n  Against the centralized CNN: {c['mean_diff']:+.4f} "
          f"(CI [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}]).")
    print("  " + ("The gap to centralization is NOT closed by better message "
                  "content." if c["ci"][1] < 0 else
                  "The gap to centralization is closed or reversed."))
p = stats.get("PopHist_vs_Proposed")
if p and p["ci"][0] > 0:
    print(f"\n  It does beat hidden-state messaging by {p['mean_diff']:+.4f}")
    print("  (CI excludes zero), which is consistent with Section VIII-B:")
    print("  those messages cost accuracy as well as bandwidth.")

json.dump(dict(scenario=SCENARIO, groups=n, seeds=SEEDS,
               message_bytes_per_bs=512, hidden_state_bytes_per_bs=463360,
               summary=summary, paired=stats),
          open(OUT / "R5_popularity_message_test.json", "w"), indent=2)
print(f"\nsaved: {OUT/'R5_popularity_message_test.json'}")
print("Cell R5b done")
