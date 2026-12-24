# ============================================================
# Cell H3c — THE SAME FOUR MODELS, WITH A LONGER BUDGET, APPLIED UNIFORMLY
#
# WHY THIS RERUN EXISTS
#   H3b diagnosed two separate-looking failures that turn out to be one:
#
#     MLP  collapsed. All three seeds emit ONE beam subset for all 213
#          validation groups, scoring 0.8464-0.8466 -- BELOW the naive
#          popularity heuristic's 0.8925. Its training loss was still
#          falling (0.8545 -> 0.5840) while its efficiency sat frozen,
#          because the cheapest minimum of a multi-hot BCE is to predict
#          the global beam marginal and give every group the same top-8.
#          Early stopping on efficiency with patience 7 then killed it at
#          epoch 6-11, before it could leave that basin.
#
#     CNN  never converged. All three seeds ran into the epoch cap still
#          improving at +0.0019 to +0.0057 per epoch.
#
#   Both are the same cause: Cell 220B's MAX_EPOCHS=40 and patience 7 were
#   chosen for 2000 training groups, and this rebuild has 995.
#
# WHY ALL FOUR MODELS ARE RERUN, NOT JUST THE TWO THAT FAILED
#   Lengthening the budget only for the models that did badly would hand
#   them a longer search than the proposed model got, and the comparison
#   would no longer be matched. The budget changes once, for everyone:
#       MAX_EPOCHS 40 -> 150,  EARLY_STOPPING_PATIENCE_EVALS 7 -> 15
#   Everything else -- optimiser, learning rate, schedule, losses, batch,
#   seeds, checkpoint selection on validation efficiency -- is untouched.
#   This is a declared deviation from 220B and the write-up will state it.
#
#   H3's results are NOT overwritten. They are kept in runs/ and this cell
#   writes to runs_long/, so both can be reported and the effect of the
#   budget itself can be seen.
#
# WHAT WOULD MAKE THIS RERUN DISHONEST, AND IS THEREFORE AVOIDED
#   Tuning the budget until the baselines look good, or stopping as soon as
#   a preferred ordering appears. The rule is fixed in advance: every model
#   runs until it early-stops on its own or hits 150 epochs, and whatever
#   that produces is what gets reported -- including the possibility that a
#   well-trained CNN or MLP overtakes the proposed model, which is exactly
#   what happened in the main deployment, where the CNN leads by 0.0113.
#
# RECONNECT-SAFE: re-run until it prints "All runs complete".
# Cost: several hours in total. Budget-limited per pass.
# ============================================================


import json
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
RUNS = DST / "runs_long"
RUNS.mkdir(parents=True, exist_ok=True)
assert (LAB / "train_labels.npz").exists(), "run H2 first"

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM
from expert import (spectral_efficiency, effective_spectral_efficiency,
                    pf_assoc_with_info, rates_from_assignment)

# ---- constants, all from Cell 220B -------------------------------------
M, NB, B_RF, U = 3, 64, 8, 181
MAX_EPOCHS, MIN_EPOCHS = 150, 12
EARLY_STOPPING_PATIENCE_EVALS = 15
LEARNING_RATE, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 1e-4, 1.0
BEAM_LOSS_WEIGHT, ASSOCIATION_LOSS_WEIGHT = 1.0, 0.5
FINAL_PF_ITERATIONS = 10
BATCH_SIZE, VAL_BATCH = 32, 32
SEEDS = [11, 22, 33]
TIME_BUDGET_MIN = 170          # stop cleanly before Colab does;
                               # the long budget needs several passes

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device {DEVICE} | torch {torch.__version__}")
if DEVICE == "cuda":
    print(f"gpu    {torch.cuda.get_device_name(0)}")

st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])
print(f"normalisation mu={MU:.6f} sd={SD:.6f} ({st.get('source')})")

BUILD = {
    "Proposed": lambda: RM.JointDecGATv14Batch(normalization_sd=SD),
    "NoMsg":    lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                  normalization_sd=SD),
    "MLP":      lambda: RM.MatchedPooledMLP(),
    "CNN":      lambda: RM.MatchedCNN2D(),
}

# ------------------------------------------------------------------
# data: load once, keep on CPU, move per batch
# ------------------------------------------------------------------
def norm_x(G):
    return ((np.log10(np.maximum(G, 1e-20)) - MU) / SD).astype(np.float32)


def load_split(split):
    files = sorted((DST / split).glob("g_*.npy"))
    lab = np.load(LAB / f"{split}_labels.npz")
    G = np.stack([np.load(f) for f in files])
    return files, G, lab


print("\nloading data")
t0 = time.time()
_, Gtr, Ltr = load_split("train")
_, Gva, Lva = load_split("val")
print(f"  train {Gtr.shape} | val {Gva.shape} [{time.time()-t0:.0f}s]")

Xtr = torch.from_numpy(norm_x(Gtr))
Ytr = torch.from_numpy(np.asarray(Ltr["beam_targets"], dtype=np.float32))
Atr = torch.from_numpy(np.asarray(Ltr["association"], dtype=np.int64))
Xva = torch.from_numpy(norm_x(Gva))
del Gtr

# validation SE and the reference, recomputed at FINAL_PF_ITERATIONS
print("preparing validation reference at "
      f"{FINAL_PF_ITERATIONS} PF iterations")
SEva = [spectral_efficiency(g) for g in Gva]
sub_va = np.asarray(Lva["subsets"])


def gm_of(SE, active, init=None):
    eff = effective_spectral_efficiency(SE, active)
    assoc, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                     initial_association=init)
    rates, _ = rates_from_assignment(eff, assoc)
    return float(np.exp(np.mean(np.log(np.maximum(rates, 1e-300)))))


REF_VA = np.array([
    gm_of(SEva[i], [set(sub_va[i, m].tolist()) for m in range(M)])
    for i in range(len(SEva))])
print(f"  reference GM mean {REF_VA.mean():.6e}")


@torch.no_grad()
def validation_efficiency(model):
    model.eval()
    sel_all, init_all = [], []
    for s in range(0, len(Xva), VAL_BATCH):
        xb = Xva[s:s + VAL_BATCH].to(DEVICE)
        beam_logits, assoc_logits = model(xb)
        sel_all.append(torch.topk(beam_logits, B_RF, dim=-1).indices.cpu().numpy())
        init_all.append(assoc_logits.argmax(dim=-1).cpu().numpy())
    sel = np.concatenate(sel_all); init = np.concatenate(init_all)
    eta = []
    for i in range(len(sel)):
        active = [set(sel[i, m].tolist()) for m in range(M)]
        for m in range(M):
            assert len(active[m]) == B_RF, f"top-k returned {len(active[m])}"
        eta.append(gm_of(SEva[i], active, init[i]) / max(REF_VA[i], 1e-30))
    return float(np.mean(eta))


# ------------------------------------------------------------------
def train_one(name, seed, deadline):
    tag = f"{name}_seed{seed}"
    ck = RUNS / f"{tag}_latest.pt"
    bestf = RUNS / f"{tag}_best.pt"
    donef = RUNS / f"{tag}_done.json"
    if donef.exists():
        return json.load(open(donef)), True

    torch.manual_seed(seed); np.random.seed(seed)
    model = BUILD[name]().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=2, min_lr=1e-5)
    beam_crit = nn.BCEWithLogitsLoss()
    assoc_crit = nn.CrossEntropyLoss()

    start, best, best_ep, stale, hist = 1, -np.inf, 0, 0, []
    if ck.exists():
        # torch >= 2.6 defaults weights_only=True, which refuses the
        # optimizer state and the python history list we store
        c = torch.load(ck, map_location=DEVICE, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"])
        start, best, best_ep = c["epoch"] + 1, c["best"], c["best_epoch"]
        stale, hist = c["stale"], c["hist"]
        print(f"  {tag}: resumed at epoch {start} (best {best:.4f})")

    n = len(Xtr)
    for ep in range(start, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, BATCH_SIZE):
            b = perm[s:s + BATCH_SIZE]
            xb, yb, ab = (Xtr[b].to(DEVICE), Ytr[b].to(DEVICE),
                          Atr[b].to(DEVICE))
            opt.zero_grad()
            beam_logits, assoc_logits = model(xb)
            loss = (BEAM_LOSS_WEIGHT * beam_crit(beam_logits, yb)
                    + ASSOCIATION_LOSS_WEIGHT
                    * assoc_crit(assoc_logits.reshape(-1, M), ab.reshape(-1)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            tot += float(loss.detach())
        eta = validation_efficiency(model)
        sch.step(eta)
        hist.append(dict(epoch=ep, loss=tot / max(1, n // BATCH_SIZE),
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
        print(f"  {tag} ep{ep:02d}/{MAX_EPOCHS} | loss {hist[-1]['loss']:.4f} "
              f"| val eta {eta:.4f} | best {best:.4f} @{best_ep}")

        if ep >= MIN_EPOCHS and stale >= EARLY_STOPPING_PATIENCE_EVALS:
            print(f"  {tag}: early stop (no improvement in {stale} evals)")
            break
        if time.time() > deadline:
            print(f"  {tag}: time budget reached, checkpointed at epoch {ep}")
            return None, False

    rec = dict(model=name, seed=seed, best_val_eta=best, best_epoch=best_ep,
               epochs_run=len(hist), history=hist)
    json.dump(rec, open(donef, "w"), indent=2)
    return rec, True


deadline = time.time() + TIME_BUDGET_MIN * 60
print(f"\ntime budget {TIME_BUDGET_MIN} min; the cell stops cleanly and "
      f"checkpoints before Colab cuts it off\n")

done, pending = [], []
for name in BUILD:
    for seed in SEEDS:
        if time.time() > deadline:
            pending.append(f"{name}_seed{seed}")
            continue
        rec, finished = train_one(name, seed, deadline)
        if finished:
            done.append(rec)
            print(f"  {name}_seed{seed} DONE  best val eta "
                  f"{rec['best_val_eta']:.4f} @ epoch {rec['best_epoch']}")
        else:
            pending.append(f"{name}_seed{seed}")

print("\n" + "=" * 78)
print("STATUS")
print("=" * 78)
alldone = []
for name in BUILD:
    etas = []
    for seed in SEEDS:
        f = RUNS / f"{name}_seed{seed}_done.json"
        if f.exists():
            etas.append(json.load(open(f))["best_val_eta"])
    state = f"{len(etas)}/{len(SEEDS)} seeds"
    if etas:
        state += f" | val eta {np.mean(etas):.4f} +/- {np.std(etas):.4f}"
    print(f"  {name:10} {state}")
    if len(etas) == len(SEEDS):
        alldone.append(name)

remaining = [f"{n}_seed{s}" for n in BUILD for s in SEEDS
             if not (RUNS / f"{n}_seed{s}_done.json").exists()]
if remaining:
    print(f"\n  {len(remaining)} run(s) still to finish: {remaining[:6]}"
          f"{' ...' if len(remaining) > 6 else ''}")
    print("  RE-RUN THIS CELL. It resumes from the last checkpoint.")
else:
    print("\n  All runs complete under the long budget.")
    print("  Next: H4 evaluates on the held-out test split, reporting")
    print("  BOTH budgets so the effect of the change is visible.")
    
print("=" * 78)
print("Cell H3c done (this pass)")
