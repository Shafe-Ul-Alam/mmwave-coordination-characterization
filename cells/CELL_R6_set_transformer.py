# ============================================================
# Cell R6 — A SET TRANSFORMER: INVARIANCE AND PERFORMANCE TOGETHER?
#
# WHAT THE REVIEW ASKED (Question 5)
#   "Since the CNN's advantage largely vanished under randomized user orders
#    but returned with order augmentation, would a set-invariant centralized
#    architecture (e.g., DeepSets/Set Transformer) close the gap to or
#    surpass your GNN while preserving robustness?"
#
# HALF OF THIS IS ALREADY ANSWERED, AND THE ANSWER IS NO
#   Reading the released source rather than assuming: MatchedPooledMLP is a
#   Deep Sets model. It applies a shared per-user encoder, pools over users
#   with mean and max -- a permutation-invariant reduction -- derives the
#   beam logits from the pooled summary alone, and forms per-user
#   association logits from [user embedding, broadcast summary]. That is
#   exactly the Deep Sets template, and the paper has been calling it "the
#   matched pooled MLP" without saying so.
#
#   Its results are therefore already evidence on Question 5: $0.8644$ on
#   the main deployment, below the naive heuristic, and on the second
#   deployment it collapsed to a single beam subset for every group. Mean
#   and max pooling discard which user wanted which beam, and the beam head
#   sees only the pooled vector.
#
# WHAT IS GENUINELY UNTESTED: ATTENTION POOLING
#   A Set Transformer replaces the fixed reduction with learned attention.
#   This cell builds one:
#     - a shared linear embedding of each user's (M x Nb) profile,
#     - three self-attention blocks over users, permutation EQUIVARIANT,
#     - pooling by multihead attention (PMA) with M learned seeds, one per
#       base station, permutation INVARIANT,
#     - a beam head reading each seed, and an association head reading
#       [user token, seed_m] for every (user, BS) pair.
#   Invariance and equivariance hold by construction, with no augmentation,
#   and the cell verifies both numerically before training rather than
#   asserting them.
#
# CAPACITY MATCHING
#   d=76 with three blocks gives 219,705 parameters against the proposed
#   model's 221,125, a difference of 0.64%. The MLP and CNN baselines in the
#   paper sit at -0.57% and +0.47%, so this is inside the same band. The
#   cell recomputes the count and refuses to train if it drifts.
#
# WHAT EACH OUTCOME MEANS
#   Beating the GNN would say the decentralized architecture was never
#   necessary and that order-invariance plus centralization is the better
#   design. Matching the CNN while being invariant by construction would
#   say the CNN's advantage is available without its brittleness. Landing
#   near the Deep Sets MLP would say the problem is centralized pooling
#   itself, not the choice of reduction. We do not steer for any of them.
#
# RECONNECT-SAFE: re-run until it prints "All runs complete".
# Cost: roughly an hour on a GPU for 3 seeds.
# ============================================================

import json
import math
import subprocess
import sys
import time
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
LAB = DST / "labels"
RUNS = DST / "runs_settrans"
RUNS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "review_response"
OUT.mkdir(parents=True, exist_ok=True)

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
from expert import (spectral_efficiency, effective_spectral_efficiency,
                    pf_assoc_with_info, rates_from_assignment)

M, NB, B_RF, U = 3, 64, 8, 181
DIM, N_BLOCKS, HEADS = 76, 3, 4
REFERENCE_PARAMS = 221_125
MAX_EPOCHS, MIN_EPOCHS = 150, 12
EARLY_STOPPING_PATIENCE_EVALS = 15
LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 1e-4, 1.0
BEAM_LOSS_WEIGHT, ASSOCIATION_LOSS_WEIGHT = 1.0, 0.5
FINAL_PF_ITERATIONS = 10
BATCH_SIZE, VAL_BATCH = 32, 32
SEEDS = [11, 22, 33]
TIME_BUDGET_MIN = 170

torch.set_num_threads(1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])
print(f"device {DEVICE} | torch {torch.__version__}")
if DEVICE == "cuda":
    print(f"gpu    {torch.cuda.get_device_name(0)}")


class MAB(nn.Module):
    """Multihead attention block: X attends to Y, then a feed-forward."""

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
        m = Y.shape[1]
        hd = d // self.h
        q = self.q(X).view(B, n, self.h, hd).transpose(1, 2)
        k = self.k(Y).view(B, m, self.h, hd).transpose(1, 2)
        v = self.v(Y).view(B, m, self.h, hd).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(hd), dim=-1)
        out = (a @ v).transpose(1, 2).reshape(B, n, d)
        X = self.n1(X + self.o(out))
        return self.n2(X + self.ff(X))


class SetTransformer(nn.Module):
    """Permutation-invariant centralized selector.

    Users are a set. Self-attention over users is equivariant; pooling by
    attention with learned seeds is invariant. Nothing in the model can
    depend on user ordering, so no augmentation is needed and none is used.
    """

    def __init__(self, d=DIM, blocks=N_BLOCKS, heads=HEADS):
        super().__init__()
        self.embed = nn.Linear(M * NB, d)
        self.blocks = nn.ModuleList([MAB(d, heads) for _ in range(blocks)])
        self.seeds = nn.Parameter(torch.randn(1, M, d) * 0.02)
        self.pool = MAB(d, heads)
        self.beam_head = nn.Linear(d, NB)
        self.assoc_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(),
                                        nn.Linear(d, 1))

    def forward(self, normalized_input):
        B, users, bs, beams = normalized_input.shape
        x = self.embed(normalized_input.reshape(B, users, bs * beams))
        for blk in self.blocks:
            x = blk(x, x)                                   # equivariant
        seeds = self.seeds.expand(B, M, x.shape[-1])
        pooled = self.pool(seeds, x)                        # invariant, (B,M,d)
        beam_logits = self.beam_head(pooled)                # (B, M, NB)
        pe = pooled.unsqueeze(1).expand(B, users, M, pooled.shape[-1])
        xe = x.unsqueeze(2).expand(B, users, M, x.shape[-1])
        assoc_logits = self.assoc_head(
            torch.cat([xe, pe], dim=-1)).squeeze(-1)        # (B, U, M)
        return beam_logits, assoc_logits


probe = SetTransformer()
n_par = sum(p.numel() for p in probe.parameters())
drift = abs(n_par - REFERENCE_PARAMS) / REFERENCE_PARAMS
print(f"\nSetTransformer: d={DIM}, {N_BLOCKS} blocks, {HEADS} heads")
print(f"  parameters {n_par:,} vs reference {REFERENCE_PARAMS:,} "
      f"({100*(n_par-REFERENCE_PARAMS)/REFERENCE_PARAMS:+.2f}%)")
assert drift < 0.01, (
    f"capacity drift {100*drift:.2f}% exceeds the 1% band the paper's other "
    f"baselines sit in; adjust DIM/N_BLOCKS before training")

# ---- invariance and equivariance, measured not assumed ----
probe.eval()
with torch.no_grad():
    t = torch.randn(2, U, M, NB)
    perm = torch.randperm(U)
    b1, a1 = probe(t)
    b2, a2 = probe(t[:, perm])
    bdev = (b1 - b2).abs().max().item()
    adev = (a1[:, perm] - a2).abs().max().item()
print(f"  beam logits invariant under user permutation : max dev {bdev:.2e}")
print(f"  association logits equivariant               : max dev {adev:.2e}")
assert bdev < 1e-4 and adev < 1e-4, (
    "the model is not permutation invariant; that is the whole point of it")
print("  invariance verified by construction, no augmentation used")

# ------------------------------------------------------------------
def norm_x(G):
    return ((np.log10(np.maximum(G, 1e-20)) - MU) / SD).astype(np.float32)


def load(split):
    files = sorted((DST / split).glob("g_*.npy"))
    return files, np.stack([np.load(f) for f in files]), \
        np.load(LAB / f"{split}_labels.npz")


print("\nloading data")
t0 = time.time()
_, Gtr, Ltr = load("train")
_, Gva, Lva = load("val")
Xtr = torch.from_numpy(norm_x(Gtr))
Ytr = torch.from_numpy(np.asarray(Ltr["beam_targets"], dtype=np.float32))
Atr = torch.from_numpy(np.asarray(Ltr["association"], dtype=np.int64))
Xva = torch.from_numpy(norm_x(Gva))
del Gtr
SEva = [spectral_efficiency(g) for g in Gva]
sub_va = np.asarray(Lva["subsets"])
print(f"  train {Xtr.shape} | val {Xva.shape} [{time.time()-t0:.0f}s]")


def gm_of(se, active, init=None):
    eff = effective_spectral_efficiency(se, active)
    a, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                 initial_association=init)
    r, _ = rates_from_assignment(eff, a)
    return float(np.exp(np.mean(np.log(np.maximum(r, 1e-300)))))


REF_VA = np.array([gm_of(SEva[i], [set(sub_va[i, m].tolist())
                                   for m in range(M)])
                   for i in range(len(SEva))])


@torch.no_grad()
def val_eta(model):
    model.eval()
    sel_all, init_all = [], []
    for s in range(0, len(Xva), VAL_BATCH):
        bl, al = model(Xva[s:s + VAL_BATCH].to(DEVICE))
        sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
        init_all.append(al.argmax(-1).cpu().numpy())
    sel = np.concatenate(sel_all); init = np.concatenate(init_all)
    return float(np.mean([
        gm_of(SEva[i], [set(sel[i, m].tolist()) for m in range(M)], init[i])
        / max(REF_VA[i], 1e-30) for i in range(len(sel))]))


def train_one(seed, deadline):
    tag = f"SetTrans_seed{seed}"
    ck, bestf, donef = (RUNS / f"{tag}_latest.pt", RUNS / f"{tag}_best.pt",
                        RUNS / f"{tag}_done.json")
    if donef.exists():
        return json.load(open(donef)), True
    torch.manual_seed(seed); np.random.seed(seed)
    model = SetTransformer().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, min_lr=1e-5)
    bc, ac = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    start, best, best_ep, stale, hist = 1, -np.inf, 0, 0, []
    if ck.exists():
        c = torch.load(ck, map_location=DEVICE, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"])
        start, best, best_ep = c["epoch"] + 1, c["best"], c["best_epoch"]
        stale, hist = c["stale"], c["hist"]
        print(f"  {tag}: resumed at epoch {start} (best {best:.4f})")
    N = len(Xtr)
    for ep in range(start, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(N); tot = 0.0
        for s in range(0, N, BATCH_SIZE):
            b = perm[s:s + BATCH_SIZE]
            xb, yb, ab = (Xtr[b].to(DEVICE), Ytr[b].to(DEVICE),
                          Atr[b].to(DEVICE))
            opt.zero_grad()
            bl, al = model(xb)
            loss = (BEAM_LOSS_WEIGHT * bc(bl, yb)
                    + ASSOCIATION_LOSS_WEIGHT
                    * ac(al.reshape(-1, M), ab.reshape(-1)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step(); tot += float(loss.detach())
        eta = val_eta(model); sch.step(eta)
        hist.append(dict(epoch=ep, loss=tot / max(1, N // BATCH_SIZE),
                         val_eta=eta))
        if eta > best:
            best, best_ep, stale = eta, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "val_eta": eta}, bestf)
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sch": sch.state_dict(), "epoch": ep, "best": best,
                    "best_epoch": best_ep, "stale": stale, "hist": hist}, ck)
        print(f"  {tag} ep{ep:03d}/{MAX_EPOCHS} | loss {hist[-1]['loss']:.4f} "
              f"| val eta {eta:.4f} | best {best:.4f} @{best_ep}")
        if ep >= MIN_EPOCHS and stale >= EARLY_STOPPING_PATIENCE_EVALS:
            print(f"  {tag}: early stop"); break
        if time.time() > deadline:
            print(f"  {tag}: time budget reached at epoch {ep}")
            return None, False
    rec = dict(seed=seed, best_val_eta=best, best_epoch=best_ep,
               epochs_run=len(hist), params=n_par, history=hist)
    json.dump(rec, open(donef, "w"), indent=2)
    return rec, True


deadline = time.time() + TIME_BUDGET_MIN * 60
print(f"\ntime budget {TIME_BUDGET_MIN} min\n")
for seed in SEEDS:
    if time.time() > deadline:
        break
    rec, done = train_one(seed, deadline)
    if done:
        print(f"  SetTrans_seed{seed} DONE  best val eta "
              f"{rec['best_val_eta']:.4f} @ epoch {rec['best_epoch']}")

etas = [json.load(open(RUNS / f"SetTrans_seed{s}_done.json"))["best_val_eta"]
        for s in SEEDS if (RUNS / f"SetTrans_seed{s}_done.json").exists()]
print("\n" + "=" * 78)
print("STATUS")
print("=" * 78)
print(f"  SetTransformer {len(etas)}/{len(SEEDS)} seeds"
      + (f" | val eta {np.mean(etas):.4f} +/- {np.std(etas):.4f}"
         if etas else ""))
if len(etas) < len(SEEDS):
    print("  RE-RUN THIS CELL. It resumes from the last checkpoint.")
else:
    print("  All runs complete.")
    print("\n  on the same validation split, for orientation:")
    print("    Deep Sets MLP (mean+max pooling) : collapsed, 0.8465")
    print("    proposed decentralized GNN       : 0.9574")
    print("    no messages                      : 0.9601")
    print("    centralized CNN                  : 0.9628")
    print(f"    Set Transformer (this cell)      : {np.mean(etas):.4f}")
    json.dump(dict(scenario=SCENARIO, seeds=SEEDS, params=n_par,
                   dim=DIM, blocks=N_BLOCKS, heads=HEADS,
                   capacity_drift=float(drift),
                   permutation_invariant=True,
                   val_eta_mean=float(np.mean(etas)),
                   val_eta_sd=float(np.std(etas)),
                   val_eta_per_seed=etas),
              open(OUT / "R6_set_transformer_val.json", "w"), indent=2)
    print(f"\n  saved: {OUT/'R6_set_transformer_val.json'}")
    print("  Next: the test-split evaluation, as for every other model.")
print("Cell R6 done (this pass)")
