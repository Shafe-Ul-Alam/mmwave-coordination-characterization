# ============================================================
# Cell R4 — DO THE RE-ADMISSION LAYERS LINK BEAMS THAT GET CO-SELECTED?
#
# WHAT THE REVIEW ASKED (weakness W8, Question 6)
#   "The overlap-aware penalty learned signs (+ then -) are insightful; can
#    you quantify how often the later re-admission layers actually link
#    beams that end up co-selected? Any causal path analyses between
#    attention maps and final subset diversity?"
#
#   The paper reports the learned weights (+2.291, -1.734, -0.842) and a
#   counterfactual that forces all three positive. That shows the signs
#   matter in aggregate. It does not show that the later layers' attention
#   is pointed at the beams actually chosen, and it does not separate the
#   layers from one another.
#
# TWO MEASUREMENTS, ONE OBSERVATIONAL AND ONE INTERVENTIONAL
#
#   (a) Co-selection lift, per layer. The attention is recomputed exactly as
#       BeamAttn2 does it -- softmax(q(h)k(h)^T/sqrt(d) - w * O) -- from the
#       hidden states captured by forward hooks, so it is the real attention
#       and not a reimplementation. For every selected beam we ask what
#       share of its most-attended partners are also selected, against the
#       base rate B_RF/Nb = 0.125 that random attention would give. A layer
#       that "links beams that end up co-selected" scores above 1; a layer
#       whose attention is unrelated to the final subset scores 1.
#
#   (b) Per-layer causal probe. For each layer separately we set its overlap
#       weight w to zero and re-run, then set it to -w and re-run, measuring
#       the change in served-set redundancy and in PF efficiency. Zeroing
#       asks what that layer's overlap term contributes; flipping asks
#       whether its sign is doing the work. This is finer than the existing
#       all-positive counterfactual, which changes three layers at once and
#       so cannot attribute the effect.
#
# WHAT WOULD FALSIFY THE PAPER'S READING
#   The paper's story is: layer 1 suppresses overlapping beams to build a
#   diverse candidate set, layers 2-3 re-admit them once diversity is
#   secured. That predicts (i) layer 1's attention should be ANTI-correlated
#   with co-selection and layers 2-3 positively correlated, and (ii) zeroing
#   layer 1 should raise redundancy more than zeroing layers 2-3. If the
#   measurements come out flat, or in the opposite order, the mechanism
#   paragraph in Section VII is decoration rather than explanation and
#   should be cut to what the counterfactual alone supports.
#
# Cost: ~10-15 min. No training.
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
RUNS = DST / "runs_long"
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
TOPK = 4                      # partners counted per selected beam
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])
BASE_RATE = (B_RF - 1) / (NB - 1)      # chance that a random other beam is selected
print(f"device {DEVICE} | chance co-selection rate {BASE_RATE:.4f}")

files = sorted((DST / "test").glob("g_*.npy"))
G = np.stack([np.load(f) for f in files])
SE = [spectral_efficiency(g) for g in G]
X = torch.from_numpy(((np.log10(np.maximum(G, 1e-20)) - MU) / SD
                      ).astype(np.float32))
stored = np.asarray(np.load(DST / "labels" / "test_labels.npz")["subsets"])
n = len(files)
print(f"{n} held-out test groups")


def redundancy(gain, active):
    lg = np.log10(np.maximum(gain, 1e-20))
    cov = 10.0 ** (lg - lg.max(axis=2, keepdims=True))
    vals = []
    for m in range(M):
        p = cov[:, m, :]
        nrm = p / np.maximum(np.linalg.norm(p, axis=0, keepdims=True), 1e-12)
        ov = nrm.T @ nrm
        b = np.asarray(sorted(active[m]), dtype=int)
        sub = ov[np.ix_(b, b)]
        vals.append(float(sub[~np.eye(len(b), dtype=bool)].mean()))
    return float(np.mean(vals))


def gm_of(se, active, init=None):
    eff = effective_spectral_efficiency(se, active)
    a, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                 initial_association=init)
    r, _ = rates_from_assignment(eff, a)
    return float(np.exp(np.mean(np.log(np.maximum(r, 1e-300)))))


REF = np.array([gm_of(SE[i], [set(stored[i, m].tolist()) for m in range(M)])
                for i in range(n)])


def forward_only(model):
    """Predictions only, no attention capture."""
    sel_all, init_all = [], []
    with torch.no_grad():
        for s in range(0, n, 16):
            bl, al = model(X[s:s + 16].to(DEVICE))
            sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
            init_all.append(al.argmax(-1).cpu().numpy())
    return np.concatenate(sel_all), np.concatenate(init_all)


def forward_with_attention_stats(model):
    """Predictions, plus co-selection statistics accumulated batch by batch.

    An earlier version stored every attention tensor and walked the nested
    list afterwards; the nesting collapsed and the analysis silently began
    iterating over the batch axis instead of the layer axis. Accumulating
    inside the loop, where the shapes are known and asserted, removes that
    whole class of mistake.
    """
    L = len(model.beam_lay)
    # Keyed by module identity rather than appended to a list. A list makes
    # the result depend on how many times each hook happens to fire, and in
    # this model each layer's hook fires twice per forward, which silently
    # doubled the captures and misaligned the layer axis. Writing into a
    # dict is idempotent: a second firing of the same module on the same
    # input overwrites with an identical tensor.
    caught = {}
    order = [id(lay) for lay in model.beam_lay]

    def hook(mod, args, out):
        hidden, overlap = args[0], args[1]
        with torch.no_grad():
            logits = (mod.q(hidden) @ mod.k(hidden).transpose(-2, -1)
                      ) / np.sqrt(hidden.shape[-1])
            logits = logits - mod.wov * overlap
            att = torch.softmax(logits, dim=-1)
            assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)),
                                  atol=1e-4), "recomputed attention is not a softmax"
            caught[id(mod)] = att.cpu().numpy()

    for lay in model.beam_lay:          # drop any hook left by a failed run
        lay._forward_hooks.clear()
    handles = [lay.register_forward_hook(hook) for lay in model.beam_lay]

    hits = np.zeros(L); tot = np.zeros(L)
    mass_sel = np.zeros(L); mass_uns = np.zeros(L); cnt = np.zeros(L)
    sel_all, init_all = [], []
    with torch.no_grad():
        for s in range(0, n, 16):
            caught.clear()
            bl, al = model(X[s:s + 16].to(DEVICE))
            sel = torch.topk(bl, B_RF, -1).indices.cpu().numpy()
            sel_all.append(sel)
            init_all.append(al.argmax(-1).cpu().numpy())

            assert len(caught) == L, (
                f"captured {len(caught)} distinct layers, expected {L}")
            B = sel.shape[0]
            for li, A in enumerate(caught[k] for k in order):
                assert A.shape == (B, M, NB, NB), (
                    f"layer {li} attention has shape {A.shape}, "
                    f"expected {(B, M, NB, NB)}")
                for bi in range(B):
                    for m in range(M):
                        S = set(sel[bi, m].tolist())
                        Am = A[bi, m]
                        msk = np.zeros(NB, bool); msk[sorted(S)] = True
                        for b in S:
                            row = Am[b].copy(); row[b] = -np.inf
                            part = np.argpartition(-row, TOPK)[:TOPK]
                            hits[li] += sum(int(p) in S for p in part)
                            tot[li] += TOPK
                            mb = msk.copy(); mb[b] = False
                            # mean per beam, not total: there are 7 other
                            # selected beams and 56 unselected ones, so
                            # comparing sums would report 7/56 = 0.125 even
                            # for perfectly uniform attention
                            mass_sel[li] += Am[b][mb].mean()
                            mass_uns[li] += Am[b][~mb].mean()
                            cnt[li] += 1
    for h in handles:
        h.remove()
    return (np.concatenate(sel_all), np.concatenate(init_all),
            hits, tot, mass_sel, mass_uns, cnt)


def evaluate(sel, init):
    eta, red = [], []
    for i in range(n):
        act = [set(sel[i, m].tolist()) for m in range(M)]
        eta.append(gm_of(SE[i], act, init[i]) / max(REF[i], 1e-30))
        red.append(redundancy(G[i], act))
    return float(np.mean(eta)), float(np.mean(red))


report = {"base_rate": BASE_RATE, "seeds": {}}
for seed in SEEDS:
    ck = RUNS / f"Proposed_seed{seed}_best.pt"
    if not ck.exists():
        print(f"  seed {seed}: no checkpoint, skipped")
        continue
    model = RM.JointDecGATv14Batch(normalization_sd=SD).to(DEVICE).eval()
    model.load_state_dict(torch.load(ck, map_location=DEVICE,
                                     weights_only=False)["model"])
    w = [float(l.wov.detach().cpu()) for l in model.beam_lay]
    print(f"\nseed {seed}: learned overlap weights w = "
          + ", ".join(f"{x:+.3f}" for x in w))

    sel, init, hits, tot, mass_sel, mass_uns, cnt = \
        forward_with_attention_stats(model)
    eta0, red0 = evaluate(sel, init)
    print(f"  baseline: eta {eta0:.4f} | redundancy {red0:.4f}")

    # ---- (a) co-selection lift per layer ----
    L = len(model.beam_lay)
    lift = (hits / np.maximum(tot, 1)) / BASE_RATE
    # both are already per-beam means, so 1.0 means "attention does not
    # distinguish selected from unselected beams"
    ratio = (mass_sel / np.maximum(cnt, 1)) / np.maximum(
        mass_uns / np.maximum(cnt, 1), 1e-12)
    print(f"  {'layer':>6}{'w':>9}{'co-sel lift':>13}{'mass sel/unsel':>16}")
    for li in range(L):
        print(f"  {li+1:6}{w[li]:+9.3f}{lift[li]:13.3f}{ratio[li]:13.3f}")

    # ---- (b) per-layer causal probe ----
    probes = {}
    for li in range(L):
        orig = model.beam_lay[li].wov.data.clone()
        for tag, val in (("zeroed", torch.zeros_like(orig)),
                         ("flipped", -orig)):
            model.beam_lay[li].wov.data = val
            s2, i2 = forward_only(model)
            e2, r2 = evaluate(s2, i2)
            probes[f"layer{li+1}_{tag}"] = dict(
                eta=e2, redundancy=r2, d_eta=e2 - eta0, d_red=r2 - red0)
            model.beam_lay[li].wov.data = orig.clone()
    model_w = w

    print(f"  {'intervention':>18}{'eta':>10}{'d eta':>10}"
          f"{'redund.':>10}{'d red':>10}")
    for k, v in probes.items():
        print(f"  {k:>18}{v['eta']:10.4f}{v['d_eta']:+10.4f}"
              f"{v['redundancy']:10.4f}{v['d_red']:+10.4f}")

    report["seeds"][seed] = dict(
        w=model_w, eta=eta0, redundancy=red0,
        co_selection_lift=lift.tolist(),
        attention_mass_ratio=ratio.tolist(), probes=probes)

# ---------------- verdict ----------------
print("\n" + "=" * 86)
print("WHAT THE MEASUREMENTS SAY")
print("=" * 86)
if report["seeds"]:
    Ls = np.array([v["co_selection_lift"] for v in report["seeds"].values()])
    ws = np.array([v["w"] for v in report["seeds"].values()])
    mean_lift, mean_w = Ls.mean(0), ws.mean(0)
    print(f"  mean learned w      : "
          + ", ".join(f"{x:+.3f}" for x in mean_w))
    print(f"  mean co-sel lift    : "
          + ", ".join(f"{x:.3f}" for x in mean_lift))
    print(f"  (1.000 = attention unrelated to the final subset)")

    later = mean_lift[1:].mean() if len(mean_lift) > 1 else float("nan")
    print(f"\n  layer 1 lift {mean_lift[0]:.3f} vs later layers "
          f"{later:.3f}")
    if later > mean_lift[0] + 0.05:
        print("  -> the later, negative-weight layers DO attend to beams that")
        print("     end up co-selected, more than the first layer does. The")
        print("     suppress-then-re-admit reading survives this test.")
    elif abs(later - mean_lift[0]) <= 0.05:
        print("  -> the layers are indistinguishable on this measure. The")
        print("     sign pattern is real but the paper should not claim the")
        print("     later layers are specifically linking co-selected beams.")
    else:
        print("  -> the FIRST layer attends to co-selected beams more than the")
        print("     later ones, which is the opposite of the stated reading.")
        print("     Section VII's mechanism paragraph must be rewritten.")

    dz = np.array([[v["probes"][f"layer{i+1}_zeroed"]["d_red"]
                    for i in range(Ls.shape[1])]
                   for v in report["seeds"].values()]).mean(0)
    print(f"\n  redundancy change when each layer's overlap term is zeroed:")
    for i, x in enumerate(dz):
        print(f"    layer {i+1}: {x:+.4f}")
    k = int(np.argmax(dz))
    print(f"  largest increase from zeroing layer {k+1}"
          + ("  (the suppressing layer, as the reading predicts)"
             if k == 0 else
             "  (NOT the first layer -- the reading does not hold)"))

json.dump(report, open(OUT / "R4_attention_probe.json", "w"), indent=2)
print(f"\nsaved: {OUT/'R4_attention_probe.json'}")
print("Cell R4 done")
