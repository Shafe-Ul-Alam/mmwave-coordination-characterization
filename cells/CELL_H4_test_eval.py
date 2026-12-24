# ============================================================
# Cell H4 — HELD-OUT TEST EVALUATION FOR THE SECOND GEOMETRY
#
# Run this once H3c prints "All runs complete". It needs no GPU and no
# training; it loads the selected checkpoints and scores them on the 213
# test groups that no model and no normalisation statistic has ever seen.
#
# It also runs if the CNN is still unfinished: missing models are reported
# as such and everything else is evaluated. Re-run it after the CNN lands
# and the table fills in.
#
# WHAT IT COMPUTES, matching the main deployment's Table V exactly
#   PF efficiency eta = GM(method) / GM(search reference), per group, where
#   the reference is the swap-refined heuristic teacher scored at the same
#   FINAL_PF_ITERATIONS = 10. Also geometric-mean rate, 5th-percentile rate,
#   Jain fairness, and served-set beam redundancy, with jain_index and
#   subset_redundancy_from_gain transcribed from Cell 220B.
#
# THE STATISTICS ARE PAIRED, as in Section VI
#   Every method sees the identical 213 groups, so the comparisons are
#   per-group differences, not differences of means. For each pair:
#   bootstrap 95% CI on the mean difference, a sign-flip permutation test
#   with 20,000 resamples (resolution floor 1/20000 = 5.0e-05), Cohen's
#   d_z, and the win rate. Seeds are averaged per group first, so the unit
#   of analysis is the group and the seed spread is reported separately.
#
# THE COMPARISON THIS SECTION EXISTS FOR
#   NoMsg minus Proposed. In the main deployment removing message passing
#   did not hurt; if the same holds here, on an independently rebuilt
#   leakage-free split at a different carrier frequency, that is a
#   replication rather than a repetition of one measurement. If it reverses,
#   that is equally reportable and the paper's claim narrows to the original
#   deployment. The cell states which happened.
#
# Cost: 3-5 minutes on CPU.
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
LAB = DST / "labels"
RUNS = DST / "runs_long"          # the uniform long budget
OUT = DST / "results"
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

M, NB, B_RF = 3, 64, 8
FINAL_PF_ITERATIONS = 10
SEEDS = [11, 22, 33]
BOOT = 20000
RNG = np.random.default_rng(20261128)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st = json.load(open(DST / "norm_stats.json"))
MU, SD = float(st["mu"]), float(st["sd"])
print(f"device {DEVICE} | normalisation mu={MU:.6f} sd={SD:.6f} "
      f"({st.get('source')})")

BUILD = {
    "Proposed": lambda: RM.JointDecGATv14Batch(normalization_sd=SD),
    "NoMsg":    lambda: RM.JointDecGATv14Ablation(use_message_passing=False,
                                                  normalization_sd=SD),
    "MLP":      lambda: RM.MatchedPooledMLP(),
    "CNN":      lambda: RM.MatchedCNN2D(),
}


# ---- metrics, transcribed from Cell 220B ----
def jain_index(rates):
    r = np.asarray(rates, dtype=np.float64)
    den = len(r) * np.sum(r ** 2)
    return 0.0 if den <= 0 else float(np.sum(r) ** 2 / den)


def subset_redundancy_from_gain(gain, active_beams):
    lg = np.log10(np.maximum(gain, 1e-20))
    coverage = 10.0 ** (lg - lg.max(axis=2, keepdims=True))
    vals = []
    for m in range(M):
        p = coverage[:, m, :]
        nrm = p / np.maximum(np.linalg.norm(p, axis=0, keepdims=True), 1e-12)
        ov = nrm.T @ nrm
        b = np.asarray(sorted(active_beams[m]), dtype=int)
        sub = ov[np.ix_(b, b)]
        vals.append(float(sub[~np.eye(len(b), dtype=bool)].mean()))
    return float(np.mean(vals))


# ---- data ----
files = sorted((DST / "test").glob("g_*.npy"))
G = np.stack([np.load(f) for f in files])
SE = [spectral_efficiency(g) for g in G]
X = torch.from_numpy(((np.log10(np.maximum(G, 1e-20)) - MU) / SD
                      ).astype(np.float32))
sub_ref = np.asarray(np.load(LAB / "test_labels.npz")["subsets"])
n = len(files)
print(f"test: {n} groups, never seen by any model or statistic")


def score(se, gain, active, init=None):
    eff = effective_spectral_efficiency(se, active)
    assoc, _, _ = pf_assoc_with_info(eff, iterations=FINAL_PF_ITERATIONS,
                                     initial_association=init)
    rates, load = rates_from_assignment(eff, assoc)
    return dict(gm=float(np.exp(np.mean(np.log(np.maximum(rates, 1e-300))))),
                p5=float(np.percentile(rates, 5)),
                jain=jain_index(rates),
                redundancy=subset_redundancy_from_gain(gain, active),
                load_std=float(np.std(load)))


REF = np.array([score(SE[i], G[i],
                      [set(sub_ref[i, m].tolist()) for m in range(M)])["gm"]
                for i in range(n)])
print(f"search reference GM mean {REF.mean():.6e}")

# ---- the non-learned baselines ----
per_group = {}
rows = []
nv = [score(SE[i], G[i], naive_top_np(SE[i], B_RF)) for i in range(n)]
per_group["Naive"] = np.array([r["gm"] for r in nv]) / REF
rows.append(dict(method="Naive + PF", seeds=0,
                 eta=float(per_group["Naive"].mean()), eta_sd=0.0,
                 gm=float(np.mean([r["gm"] for r in nv])),
                 p5=float(np.mean([r["p5"] for r in nv])),
                 jain=float(np.mean([r["jain"] for r in nv])),
                 redundancy=float(np.mean([r["redundancy"] for r in nv]))))
per_group["Reference"] = np.ones(n)
rows.append(dict(method="Search reference", seeds=0, eta=1.0, eta_sd=0.0,
                 gm=float(REF.mean()), p5=np.nan, jain=np.nan,
                 redundancy=np.nan))

# ---- the learned models ----
missing = []
seed_spread = {}
for name in BUILD:
    etas, mets, got = [], [], []
    for seed in SEEDS:
        ck = RUNS / f"{name}_seed{seed}_best.pt"
        if not ck.exists():
            continue
        model = BUILD[name]().to(DEVICE).eval()
        model.load_state_dict(torch.load(ck, map_location=DEVICE,
                                         weights_only=False)["model"])
        sel_all, init_all = [], []
        with torch.no_grad():
            for s in range(0, n, 32):
                bl, al = model(X[s:s + 32].to(DEVICE))
                sel_all.append(torch.topk(bl, B_RF, -1).indices.cpu().numpy())
                init_all.append(al.argmax(-1).cpu().numpy())
        sel = np.concatenate(sel_all); init = np.concatenate(init_all)
        res = [score(SE[i], G[i], [set(sel[i, m].tolist()) for m in range(M)],
                     init[i]) for i in range(n)]
        etas.append(np.array([r["gm"] for r in res]) / REF)
        mets.append(res); got.append(seed)
    if not etas:
        missing.append(name)
        print(f"  {name}: no checkpoints yet -- skipped")
        continue
    per_group[name] = np.mean(etas, axis=0)        # average seeds per group
    seed_spread[name] = float(np.std([e.mean() for e in etas], ddof=1)
                              if len(etas) > 1 else 0.0)
    rows.append(dict(
        method=name, seeds=len(got),
        eta=float(per_group[name].mean()), eta_sd=seed_spread[name],
        gm=float(np.mean([[r["gm"] for r in mm] for mm in mets])),
        p5=float(np.mean([[r["p5"] for r in mm] for mm in mets])),
        jain=float(np.mean([[r["jain"] for r in mm] for mm in mets])),
        redundancy=float(np.mean([[r["redundancy"] for r in mm]
                                  for mm in mets]))))

print("\n" + "=" * 92)
print(f"HELD-OUT TEST, {SCENARIO} rebuilt under Protocol A "
      f"({n} groups, {len(SEEDS)} seeds)")
print("=" * 92)
print(f"{'method':18}{'seeds':>6}{'eta':>10}{'+/-':>9}{'GM rate':>12}"
      f"{'5th pct':>11}{'Jain':>8}{'redund.':>9}")
for r in rows:
    print(f"{r['method']:18}{r['seeds']:6}{r['eta']:10.4f}{r['eta_sd']:9.4f}"
          f"{r['gm']:12.3e}{r['p5']:11.3e}{r['jain']:8.4f}"
          f"{r['redundancy']:9.4f}")
if missing:
    print(f"\n  NOT YET TRAINED: {missing} -- rerun H3c, then this cell again")


# ---- paired statistics ----
def paired(a, b, label):
    d = a - b
    k = len(d)
    bs = np.array([d[RNG.integers(0, k, k)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, k))
    p = max((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean(), 1.0 / BOOT)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    win = float((d > 0).mean())
    print(f"  {label:28}{d.mean():+9.4f}  [{lo:+7.4f},{hi:+7.4f}]  "
          f"p={p:.5f}  d_z={dz:+6.2f}  win {100*win:5.1f}%")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p), dz=float(dz), win_rate=win, n=k)


print("\n" + "=" * 92)
print("PAIRED COMPARISONS (same 213 groups, seeds averaged per group)")
print("=" * 92)
stats = {}
pairs = [("NoMsg", "Proposed", "NoMsg - Proposed"),
         ("Proposed", "Naive", "Proposed - naive"),
         ("CNN", "Proposed", "CNN - Proposed"),
         ("MLP", "Proposed", "MLP - Proposed"),
         ("MLP", "Naive", "MLP - naive")]
for a, b, label in pairs:
    if a in per_group and b in per_group:
        stats[f"{a}_vs_{b}"] = paired(per_group[a], per_group[b], label)

print("\n" + "=" * 92)
print("WHAT THIS SECTION WAS FOR")
print("=" * 92)
key = stats.get("NoMsg_vs_Proposed")
if key:
    lo, hi = key["ci"]
    if lo > 0:
        verdict = ("removing message passing IMPROVES efficiency here, "
                   "significantly")
    elif hi < 0:
        verdict = ("removing message passing HURTS here -- the main "
                   "deployment's finding does NOT replicate")
    else:
        verdict = ("removing message passing changes nothing measurable "
                   "(CI contains zero)")
    print(f"  {verdict}.")
    print(f"  diff {key['mean_diff']:+.4f}, CI [{lo:+.4f},{hi:+.4f}], "
          f"p={key['p']:.5f}, win rate {100*key['win_rate']:.1f}%")
    print("\n  Main deployment, for comparison: the message-free ablation")
    print("  scored 0.9634 against the full model's 0.9618, i.e. +0.0016.")
    print("  A second, independently rebuilt, leakage-free split at a")
    print("  different carrier frequency agreeing with that is a")
    print("  replication; disagreeing would narrow the claim to O1_28.")
if "MLP" in per_group and "Naive" in per_group:
    print(f"\n  The pooled MLP collapsed during training (H3b: one beam subset")
    print("  for all groups, under both epoch budgets). Its row above is")
    print("  therefore a constant predictor, not a trained baseline, and the")
    print("  write-up must say so rather than present it as a comparison.")

import csv
with open(OUT / "H4_test_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
np.savez_compressed(OUT / "H4_per_group_eta.npz",
                    **{k: v for k, v in per_group.items()}, reference=REF)
json.dump(dict(scenario=SCENARIO, protocol="A (receiver-ID disjoint)",
               groups=n, seeds=SEEDS, budget="MAX_EPOCHS=150, patience=15",
               final_pf_iterations=FINAL_PF_ITERATIONS,
               bootstrap_resamples=BOOT, summary=rows, paired=stats,
               seed_spread=seed_spread, missing_models=missing,
               note=("Protocol B is not available for this scenario: the "
                     "coordinate bank covers 52.8% of its receivers and "
                     "belongs to O1_28's grid")),
          open(OUT / "H4_test_results.json", "w"), indent=2)
print(f"\nsaved: {OUT/'H4_test_results.json'}")
print("Cell H4 done")
