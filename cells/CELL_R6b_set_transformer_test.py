# ============================================================
# Cell R6b — SET TRANSFORMER ON TEST, AND WHY IT LANDED WHERE IT DID
#
# R6 trained it: 0.8472 +/- 0.0001 on validation, against the Deep Sets
# MLP's 0.8465 and the GNN's 0.9574. Two independently designed
# permutation-invariant centralized models stopping at the same number,
# with a seed spread of 0.0001, is not a coincidence. This cell checks the
# obvious hypothesis -- that both collapse to one beam subset for every
# group -- rather than inferring it from a flat validation curve, and
# scores the model on the held-out split as for every other model.
#
# WHY THE HYPOTHESIS MATTERS FOR THE ANSWER TO QUESTION 5
#   If both collapse, then permutation invariance is NOT what is costing
#   them, because the proposed GNN is also permutation invariant
#   (Proposition 5, verified numerically) and scores 0.95. What separates
#   them is where the beam logits come from: the GNN's beam head reads
#   seven explicit per-beam statistics of the user population, while both
#   set models must regenerate all M x Nb logits from a single pooled
#   vector. That is a statement about the head, not about symmetry, and it
#   is a more useful answer to the reviewer than "no".
#
#   If instead the Set Transformer produces varied subsets and still scores
#   0.847, the hypothesis is wrong and the explanation has to be found
#   elsewhere. The cell reports which.
#
# Cost: 3-5 minutes. No training.
# ============================================================

import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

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
from expert import (spectral_efficiency, naive_top_np,
                    effective_spectral_efficiency, pf_assoc_with_info,
                    rates_from_assignment)

M, NB, B_RF, U = 3, 64, 8, 181
DIM, N_BLOCKS, HEADS = 76, 3, 4
FINAL_PF_ITERATIONS = 10
SEEDS = [11, 22, 33]
BOOT = 20000
RNG = np.random.default_rng(20261204)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])


class MAB(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d); self.o = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(),
                                nn.Linear(2 * d, d))

    def forward(self, X, Y):
        B, n, d = X.shape
        m = Y.shape[1]; hd = d // self.h
        q = self.q(X).view(B, n, self.h, hd).transpose(1, 2)
        k = self.k(Y).view(B, m, self.h, hd).transpose(1, 2)
        v = self.v(Y).view(B, m, self.h, hd).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(hd), dim=-1)
        X = self.n1(X + self.o((a @ v).transpose(1, 2).reshape(B, n, d)))
        return self.n2(X + self.ff(X))


class SetTransformer(nn.Module):
    def __init__(self, d=DIM, blocks=N_BLOCKS, heads=HEADS):
        super().__init__()
        self.embed = nn.Linear(M * NB, d)
        self.blocks = nn.ModuleList([MAB(d, heads) for _ in range(blocks)])
        self.seeds = nn.Parameter(torch.randn(1, M, d) * 0.02)
        self.pool = MAB(d, heads)
        self.beam_head = nn.Linear(d, NB)
        self.assoc_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(),
                                        nn.Linear(d, 1))

    def forward(self, x):
        B, users, bs, beams = x.shape
        h = self.embed(x.reshape(B, users, bs * beams))
        for blk in self.blocks:
            h = blk(h, h)
        pooled = self.pool(self.seeds.expand(B, M, h.shape[-1]), h)
        beam_logits = self.beam_head(pooled)
        pe = pooled.unsqueeze(1).expand(B, users, M, pooled.shape[-1])
        xe = h.unsqueeze(2).expand(B, users, M, h.shape[-1])
        return beam_logits, self.assoc_head(
            torch.cat([xe, pe], dim=-1)).squeeze(-1)


SPECS = {
    "SetTrans": (DST / "runs_settrans", "SetTrans_seed{}_best.pt",
                 lambda: SetTransformer()),
    "MLP":      (DST / "runs_long", "MLP_seed{}_best.pt",
                 lambda: RM.MatchedPooledMLP()),
    "NoMsg":    (DST / "runs_long", "NoMsg_seed{}_best.pt",
                 lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                   normalization_sd=SD)),
    "CNN":      (DST / "runs_long", "CNN_seed{}_best.pt",
                 lambda: RM.MatchedCNN2D()),
}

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
NAIVE = np.array([gm_of(SE[i], naive_top_np(SE[i], B_RF))
                  for i in range(n)]) / REF
print(f"naive heuristic: {NAIVE.mean():.4f}\n")

print(f"{'model':10}{'eta':>9}{'+/-':>9}{'distinct subsets':>20}")
print("-" * 48)
per_group, summary = {}, {}
for name, (rundir, pat, make) in SPECS.items():
    etas, distinct = [], []
    for seed in SEEDS:
        ck = rundir / pat.format(seed)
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
        keys = {tuple(tuple(sorted(sel[i, m].tolist())) for m in range(M))
                for i in range(n)}
        distinct.append(len(keys))
        etas.append(np.array([
            gm_of(SE[i], [set(sel[i, m].tolist()) for m in range(M)], init[i])
            / max(REF[i], 1e-30) for i in range(n)]))
    if not etas:
        print(f"{name:10}  no checkpoints"); continue
    per_group[name] = np.mean(etas, axis=0)
    sd = float(np.std([e.mean() for e in etas], ddof=1)) if len(etas) > 1 else 0.0
    summary[name] = dict(eta=float(per_group[name].mean()), sd=sd,
                         distinct_subsets=distinct, seeds=len(etas))
    print(f"{name:10}{per_group[name].mean():9.4f}{sd:9.4f}"
          f"{str(distinct):>20}")

print("\n" + "=" * 80)
print("DID THE SET MODELS COLLAPSE?")
print("=" * 80)
collapsed = [k for k, v in summary.items()
             if max(v["distinct_subsets"]) == 1]
varied = [k for k, v in summary.items() if min(v["distinct_subsets"]) > 1]
print(f"  one subset for all {n} groups : {collapsed if collapsed else 'none'}")
print(f"  input-dependent subsets       : {varied if varied else 'none'}")

if {"SetTrans", "MLP"} <= set(collapsed):
    print("\n  Both permutation-invariant centralized models collapse, and the")
    print("  no-message GNN -- which is ALSO permutation invariant -- does")
    print("  not. Invariance is therefore not what costs them.")
    print("  What differs is the beam head's input: the GNN reads seven")
    print("  explicit per-beam statistics of the user population, while both")
    print("  set models must regenerate all M x Nb logits from one pooled")
    print("  vector, and at this data scale they instead emit the population")
    print("  average.")
elif "SetTrans" in collapsed:
    print("\n  The Set Transformer collapses but the Deep Sets MLP does not;")
    print("  attention pooling is not the fix and may be harder to train.")
else:
    print("\n  The Set Transformer does NOT collapse, so its score has some")
    print("  other cause. The pooled-head explanation does not hold and must")
    print("  not be written into the paper.")


def paired(a, b, label):
    d = a - b; k = len(d)
    bs = np.array([d[RNG.integers(0, k, k)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, k))
    p = max((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean(), 1.0 / BOOT)
    print(f"  {label:26}{d.mean():+9.4f}  [{lo:+7.4f},{hi:+7.4f}]  p={p:.5f}")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p))


print("\nPAIRED, SAME GROUPS")
stats = {}
for a, b in [("SetTrans", "MLP"), ("SetTrans", "NoMsg"), ("SetTrans", "CNN")]:
    if a in per_group and b in per_group:
        stats[f"{a}_vs_{b}"] = paired(per_group[a], per_group[b], f"{a} - {b}")
if "SetTrans" in per_group:
    stats["SetTrans_vs_naive"] = paired(per_group["SetTrans"], NAIVE,
                                        "SetTrans - naive")

json.dump(dict(scenario=SCENARIO, groups=n, seeds=SEEDS,
               naive_eta=float(NAIVE.mean()), summary=summary,
               collapsed=collapsed, paired=stats),
          open(OUT / "R6_set_transformer_test.json", "w"), indent=2)
print(f"\nsaved: {OUT/'R6_set_transformer_test.json'}")
print("Cell R6b done")
