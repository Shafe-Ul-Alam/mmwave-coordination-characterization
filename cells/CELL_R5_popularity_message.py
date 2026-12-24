# ============================================================
# Cell R5 — A TARGETED MESSAGE: PER-BEAM POPULARITY HISTOGRAMS
#
# WHAT THE REVIEW ASKED (weakness W3, Question 7)
#   "The messaging design evaluated (hidden-state GRU passing) is only one
#    family; the negative result about messaging may not hold for richer or
#    more targeted message contents."
#   "Could your load-only scalar exchange refinement be extended to share
#    minimal extra state (e.g., per-beam popularity histograms) to capture
#    association-mediated coupling better, and if so, does it close the gap
#    to the centralized CNN without heavy messaging?"
#
# WHY THIS IS THE RIGHT MESSAGE TO TRY, NOT AN ARBITRARY ONE
#   Cell R2 established that with the per-BS user population held fixed,
#   interference cannot reorder a cell's own beams at all: eq. (4)
#   interference is beam-independent at the victim. Every path by which
#   coordination could help therefore runs through the ASSOCIATION. A
#   per-beam popularity histogram is exactly a statement about which users a
#   cell expects to attract, so it is the association-relevant content, and
#   it is the content the review names. If a targeted message cannot help
#   where an untargeted one did not, the negative result is considerably
#   harder to attribute to message design.
#
# THE VARIANT
#   Start from the ablation with hidden-state message passing OFF, so the
#   only inter-cell information is the new one. Each BS broadcasts its
#   per-beam popularity vector; each receiving BS appends, as an eighth beam
#   feature, the mean of the other base stations' popularity at the same
#   beam index. Beam indices are comparable across cells because all three
#   share one DFT codebook, so index b is the same angular direction
#   relative to each array -- an assumption that is explicit here and would
#   not hold for per-cell learned codebooks.
#
#   Implemented by overriding _beam_features only, so the rest of the
#   forward pass, the training recipe and the evaluation are untouched and
#   any difference is attributable to the message.
#
# COST OF THE MESSAGE
#   (M-1) x Nb float32 = 2 x 64 x 4 = 512 bytes per BS per decision, against
#   463,360 bytes for the four-round hidden-state exchange: about 900x less.
#   If this closes the gap, the paper's cost accounting changes materially.
#
# WHAT COUNTS AS WHICH ANSWER
#   The comparison is against the message-free ablation (0.9549 on this
#   deployment) and the centralized CNN (0.9592). Beating NoMsg means
#   targeted messaging helps where untargeted did not. Reaching the CNN
#   means the decentralized/centralized gap was a message-content problem.
#   Landing on NoMsg means the negative result survives a second, better-
#   motivated message family. All three are reportable.
#
# RECONNECT-SAFE: re-run until it prints "All runs complete".
# Cost: roughly an hour on a GPU for 3 seeds.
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
RUNS = DST / "runs_pophist"
RUNS.mkdir(parents=True, exist_ok=True)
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

M, NB, B_RF, U = 3, 64, 8, 181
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


class PopHistGNN(RM.JointDecGATv14Ablation):
    """Message-free backbone plus one broadcast per-beam popularity vector.

    Only _beam_features changes. Feature 0 of the base class is the per-BS
    popularity histogram (verified against the released source), so the
    neighbour term is obtained from it without recomputation, and the
    eighth feature is the mean popularity the OTHER base stations place on
    the same beam index.
    """

    def _beam_features(self, normalized_input, power, overlap):
        f = super()._beam_features(normalized_input, power, overlap)
        pop = f[..., 0]                            # (B, M, NB)
        total = pop.sum(dim=1, keepdim=True)       # (B, 1, NB)
        neighbour = (total - pop) / max(M - 1, 1)  # (B, M, NB)
        return torch.cat([f, neighbour.unsqueeze(-1)], dim=-1)


def build():
    return PopHistGNN(use_message_passing=False, number_of_features=8,
                      normalization_sd=SD)


probe = build()
n_par = sum(p.numel() for p in probe.parameters())
print(f"\nPopHistGNN parameters: {n_par:,}")
print(f"  reference (JointDecGATv14Batch): 221,125")
print(f"  difference: {n_par - 221125:+,}  "
      f"({100*(n_par-221125)/221125:+.3f}%) -- one extra input column on")
print("  beam_in. Not exactly capacity matched, and the write-up says so.")
with torch.no_grad():
    t = torch.randn(2, U, M, NB)
    bl, al = probe(t)
    assert tuple(bl.shape) == (2, M, NB) and tuple(al.shape) == (2, U, M), \
        f"unexpected output shapes {bl.shape}, {al.shape}"
    # the eighth feature must actually be the neighbours' popularity
    pw, ov = probe._coverage(t)
    ff = probe._beam_features(t, pw, ov)
    assert ff.shape[-1] == 8, f"expected 8 features, got {ff.shape[-1]}"
    own, nbr = ff[..., 0], ff[..., 7]
    tot = own.sum(1, keepdim=True)
    assert torch.allclose(nbr, (tot - own) / (M - 1), atol=1e-6), \
        "the neighbour feature is not the other cells' popularity"
print("  shape and feature checks passed")

MSG_BYTES = (M - 1) * NB * 4
print(f"\nmessage volume: {MSG_BYTES} B per BS per decision, against "
      f"463,360 B for hidden-state exchange ({463360/MSG_BYTES:.0f}x less)")

# ------------------------------------------------------------------
def norm_x(G):
    return ((np.log10(np.maximum(G, 1e-20)) - MU) / SD).astype(np.float32)


def load(split):
    files = sorted((DST / split).glob("g_*.npy"))
    lab = np.load(LAB / f"{split}_labels.npz")
    return files, np.stack([np.load(f) for f in files]), lab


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
    tag = f"PopHist_seed{seed}"
    ck, bestf, donef = (RUNS / f"{tag}_latest.pt", RUNS / f"{tag}_best.pt",
                        RUNS / f"{tag}_done.json")
    if donef.exists():
        return json.load(open(donef)), True
    torch.manual_seed(seed); np.random.seed(seed)
    model = build().to(DEVICE)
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
               epochs_run=len(hist), params=n_par, message_bytes=MSG_BYTES,
               history=hist)
    json.dump(rec, open(donef, "w"), indent=2)
    return rec, True


deadline = time.time() + TIME_BUDGET_MIN * 60
print(f"\ntime budget {TIME_BUDGET_MIN} min\n")
for seed in SEEDS:
    if time.time() > deadline:
        break
    rec, done = train_one(seed, deadline)
    if done:
        print(f"  PopHist_seed{seed} DONE  best val eta "
              f"{rec['best_val_eta']:.4f} @ epoch {rec['best_epoch']}")

etas = [json.load(open(RUNS / f"PopHist_seed{s}_done.json"))["best_val_eta"]
        for s in SEEDS if (RUNS / f"PopHist_seed{s}_done.json").exists()]
print("\n" + "=" * 78)
print("STATUS")
print("=" * 78)
print(f"  PopHist {len(etas)}/{len(SEEDS)} seeds"
      + (f" | val eta {np.mean(etas):.4f} +/- {np.std(etas):.4f}"
         if etas else ""))
if len(etas) < len(SEEDS):
    print("  RE-RUN THIS CELL. It resumes from the last checkpoint.")
else:
    print("  All runs complete.")
    print(f"\n  for orientation, on the same validation split:")
    print(f"    no messages at all : 0.9601")
    print(f"    hidden-state msgs  : 0.9574")
    print(f"    centralized CNN    : 0.9628")
    print(f"    popularity msgs    : {np.mean(etas):.4f}  <- this cell")
    print("\n  Next: run the test-split evaluation to place this row beside")
    print("  the others with paired statistics.")
    json.dump(dict(scenario=SCENARIO, seeds=SEEDS, params=n_par,
                   message_bytes_per_bs=MSG_BYTES,
                   hidden_state_bytes_per_bs=463360,
                   val_eta_mean=float(np.mean(etas)),
                   val_eta_sd=float(np.std(etas)),
                   val_eta_per_seed=etas),
              open(OUT / "R5_popularity_message_val.json", "w"), indent=2)
    print(f"\nsaved: {OUT/'R5_popularity_message_val.json'}")
print("Cell R5 done (this pass)")
