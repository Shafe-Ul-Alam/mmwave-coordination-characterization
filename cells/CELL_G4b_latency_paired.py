# ============================================================
# Cell G4b — LATENCY, PAIRED, WITH A NOISE FLOOR AND A BATCH SWEEP
#
# WHAT G4 GOT WRONG (my bug)
#   G4 built the ablation as JointDecGATv14Ablation(). I did not check the
#   signature closely enough: its arguments are KEYWORD-ONLY and every flag
#   DEFAULTS TO True --
#       def __init__(self, *, use_overlap_attention=True,
#                    use_redundancy_feature=True, use_message_passing=True,
#                    use_beam_attention=True, ...)
#   so that call instantiates the COMPLETE model, not a message-free one. The
#   identical parameter count in G4's output (221,125 for both) was the clue I
#   should have read: the class is documented as parameter-count preserving,
#   and with all flags on it is computationally identical to
#   JointDecGATv14Batch.
#
#   So G4 timed the same computation twice and I reported the difference as a
#   real inversion. It is not. The correct reading is the opposite, and it is
#   more useful:
#
#       the SAME computation, timed twice in the same interleaved run, gave
#       medians of 13.845 ms and 17.186 ms -- a 24% spread -- while the means
#       agreed to 0.5% (17.743 vs 17.831 ms).
#
#   That is a direct, in-run measurement of the noise floor, and it is larger
#   than any difference the paper ever claimed between the GNN variants.
#   Whatever the original "message-free is slower" inversion was, it was this.
#
# WHAT THIS CELL DOES INSTEAD
#   1. Times the ablation BOTH ways from the same class: all flags on
#      (computationally identical to the full model -> a built-in control that
#      must come out equal) and use_message_passing=False (the variant the
#      paper's ablation column is about).
#   2. Keeps per-repetition RAW samples, which G4 discarded. Without them no
#      paired test is possible, and a difference of medians with overlapping
#      IQRs cannot be interpreted.
#   3. Runs the paper's own paired statistics on the differences: bootstrap
#      95% CI and a sign-flip permutation test, 20,000 resamples, matching
#      Section VI.
#   4. Sweeps BATCH SIZE. G4's numbers suggest the GNN is bound by kernel
#      launch overhead rather than arithmetic: the paper's own complexity
#      accounting gives about 3.5e7 FLOPs per decision, which a T4 at roughly
#      8 TFLOP/s fp32 would execute in about 4 microseconds, against 13.8 ms
#      measured -- a factor of some 3,000. If that diagnosis is right,
#      per-decision latency must fall steeply with batch size, because the
#      launch cost is paid once per batch rather than once per decision. If it
#      does not fall, the diagnosis is wrong. Either way the paper can state
#      what the cost actually is instead of reporting an unexplained number.
#
# Cost: ~10 minutes. No training, no checkpoints.
# ============================================================

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/Thesis/spread64_clean_uid_v3")
TEST = ROOT / "test"
Q1 = ROOT / "q1_data"
Q1.mkdir(parents=True, exist_ok=True)

N_THREADS = 1
WARMUP = 30
REPS = 200                 # raw samples kept, so the paired test has power
BOOT = 20000               # matches the paper's resample count
BATCHES = [1, 2, 4, 8, 16, 32]
RNG = np.random.default_rng(20261113)

torch.set_num_threads(N_THREADS)
torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device {DEVICE} | threads {torch.get_num_threads()} | "
      f"torch {torch.__version__}")
if DEVICE == "cuda":
    print(f"gpu    {torch.cuda.get_device_name(0)}")

# ------------------------------------------------------------------
REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM

# confirm, rather than assume, what the flags are
import inspect
sig = inspect.signature(RM.JointDecGATv14Ablation.__init__)
flags = {k: v.default for k, v in sig.parameters.items()
         if k.startswith("use_")}
print(f"\nablation flag defaults: {flags}")
assert all(v is True for v in flags.values()), (
    "the ablation flag defaults are not all True; this cell's control "
    "assumption is wrong -- send this output back")

BUILD = {
    "Proposed (full)":        lambda: RM.JointDecGATv14Batch(),
    "Ablation, all flags on": lambda: RM.JointDecGATv14Ablation(),
    "Ablation, no messages":  lambda: RM.JointDecGATv14Ablation(
                                          use_message_passing=False),
    "Matched MLP":            lambda: RM.MatchedPooledMLP(),
    "Matched CNN":            lambda: RM.MatchedCNN2D(),
}

models, params = {}, {}
for name, build in BUILD.items():
    m = build().to(DEVICE).eval()
    models[name] = m
    params[name] = sum(p.numel() for p in m.parameters())
    print(f"  {name:24} {params[name]:,} params")
NAMES = list(models)

print("\nThe first two rows are the SAME computation. Any difference between")
print("them is measurement noise, and it calibrates everything else.")

# ------------------------------------------------------------------
files = sorted(TEST.glob("g_*.npy"))
need = REPS + WARMUP
assert len(files) >= need, f"need {need} groups, found {len(files)}"
raw = [np.load(f).astype(np.float32) for f in files[:need]]
U, M, NB = raw[0].shape
scale = max(float(max(g.max() for g in raw)), 1e-30)
ten = [torch.from_numpy((g / scale)[None].astype(np.float32)).to(DEVICE)
       for g in raw]
assert torch.isfinite(ten[0]).all(), "input not finite"
print(f"\ninstance U={U}, M={M}, Nb={NB}")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ------------------------------------------------------------------
print(f"\nwarm-up {WARMUP} per method")
with torch.no_grad():
    for i in range(WARMUP):
        for n in NAMES:
            models[n](ten[i])
        sync()

print(f"timing  {REPS} reps, interleaved in RANDOMISED order, raw samples kept")
print("  (order is reshuffled every repetition: a fixed round-robin would let")
print("   position in the cycle act as a systematic per-method cost, which the")
print("   identical-computation control would then report as a real effect)")
samp = {n: [] for n in NAMES}
position = {n: [] for n in NAMES}
with torch.no_grad():
    for r in range(REPS):
        x = ten[WARMUP + r]
        order = list(NAMES)
        RNG.shuffle(order)
        for k, n in enumerate(order):
            sync(); t0 = time.perf_counter()
            models[n](x)
            sync(); samp[n].append((time.perf_counter() - t0) * 1e3)
            position[n].append(k)
        if (r + 1) % 50 == 0:
            print(f"  {r+1}/{REPS}")
samp = {n: np.asarray(v) for n, v in samp.items()}
position = {n: np.asarray(v) for n, v in position.items()}

# Is there a position effect at all? Each sample is expressed RELATIVE to its
# own method's median before pooling, otherwise the comparison is confounded by
# which methods happened to land in which slot (the MLP is 14x cheaper than the
# GNN, so raw medians by position would mostly measure the draw).
pos_all = np.concatenate([position[n] for n in NAMES])
rel_all = np.concatenate([samp[n] / np.median(samp[n]) for n in NAMES])
by_pos = {int(k): round(float(np.median(rel_all[pos_all == k])), 4)
          for k in range(len(NAMES))}
print(f"\nrelative latency by position in the cycle (1.0 = own median):")
print(f"  {by_pos}")
spread = max(by_pos.values()) - min(by_pos.values())
print(f"  spread across positions: {100*spread:.1f}%  "
      + ("-> position matters, and randomising it was necessary"
         if spread > 0.05 else "-> position is not a large effect"))


def desc(v):
    return dict(median=float(np.median(v)), mean=float(v.mean()),
                sd=float(v.std(ddof=1)), p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)), min=float(v.min()),
                max=float(v.max()), n=int(len(v)))


print("\n" + "=" * 92)
print(f"FORWARD LATENCY, ms   ({N_THREADS} thread, {DEVICE}, batch 1, "
      f"{REPS} interleaved reps)")
print("=" * 92)
print(f"{'method':26}{'median':>9}{'mean':>9}{'sd':>8}"
      f"{'IQR':>20}{'min':>9}")
for n in NAMES:
    d = desc(samp[n])
    print(f"{n:26}{d['median']:9.3f}{d['mean']:9.3f}{d['sd']:8.3f}"
          f"  [{d['p25']:7.3f},{d['p75']:7.3f}]{d['min']:9.3f}")


def paired(a, b, label):
    """Bootstrap CI and sign-flip permutation test on paired differences."""
    d = a - b
    n = len(d)
    bs = np.array([d[RNG.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    obs = abs(d.mean())
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, n))
    null = np.abs((signs * d).mean(axis=1))
    p = max((null >= obs).mean(), 1.0 / BOOT)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    print(f"  {label:38} diff {d.mean():+8.3f} ms  "
          f"CI [{lo:+7.3f},{hi:+7.3f}]  p={p:.5f}  d_z={dz:+.2f}")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p), dz=float(dz), n=n)


print("\nPAIRED COMPARISONS (same instance presented to both, same rep)")
stats = {}
stats["control_same_computation"] = paired(
    samp["Ablation, all flags on"], samp["Proposed (full)"],
    "CONTROL: identical computation")
stats["messages_cost"] = paired(
    samp["Ablation, all flags on"], samp["Ablation, no messages"],
    "message passing on - off")
stats["mlp_vs_proposed"] = paired(
    samp["Matched MLP"], samp["Proposed (full)"], "MLP - proposed")
stats["cnn_vs_proposed"] = paired(
    samp["Matched CNN"], samp["Proposed (full)"], "CNN - proposed")

print("\nHOW TO READ THE CONTROL")
c = stats["control_same_computation"]
if c["ci"][0] <= 0 <= c["ci"][1]:
    print("  The control CI contains zero, as it must: the two identical")
    print("  computations are not distinguishable. Any other comparison whose")
    print("  effect is smaller than this control's spread is unreportable.")
else:
    print("  The control CI EXCLUDES zero, which should be impossible for two")
    print("  identical computations. Something in the harness is ordered or")
    print("  stateful -- the position in the round-robin is the first suspect.")
    print("  Treat every other number in this cell as unsafe until explained.")

# ------------------------------------------------------------------
# batch sweep: is this launch-bound or arithmetic-bound?
# ------------------------------------------------------------------
print("\n" + "=" * 92)
print("BATCH SWEEP — per-decision latency vs batch size")
print("=" * 92)
sweep = {}
big = np.stack([g / scale for g in raw[:max(BATCHES)]]).astype(np.float32)
for n in ["Proposed (full)", "Matched MLP", "Matched CNN"]:
    row = {}
    with torch.no_grad():
        for B in BATCHES:
            x = torch.from_numpy(big[:B]).to(DEVICE)
            for _ in range(10):
                models[n](x)
            sync()
            ts = []
            for _ in range(30):
                sync(); t0 = time.perf_counter()
                models[n](x)
                sync(); ts.append((time.perf_counter() - t0) * 1e3)
            row[B] = float(np.median(ts) / B)
    sweep[n] = row
    line = f"  {n:20}"
    for B in BATCHES:
        line += f"B={B:<3}{row[B]:7.3f}  "
    print(line + "ms/decision")

p = sweep["Proposed (full)"]
ratio = p[BATCHES[0]] / p[BATCHES[-1]]
print(f"\n  proposed model: {p[1]:.3f} ms/decision at batch 1 -> "
      f"{p[max(BATCHES)]:.3f} at batch {max(BATCHES)}  ({ratio:.1f}x cheaper)")
if ratio > 4:
    print("  Per-decision cost collapses with batch size, so the batch-1")
    print("  figure is dominated by fixed per-call overhead (kernel launch and")
    print("  Python dispatch), not by arithmetic. The paper should report the")
    print("  batch-1 number as an overhead-bound upper bound and give the")
    print("  amortised figure alongside it, because a base station scheduling")
    print("  many groups per slot pays the amortised cost.")
else:
    print("  Per-decision cost is roughly flat in batch size, so the model is")
    print("  genuinely arithmetic- or memory-bound and the batch-1 number is")
    print("  the real cost. The launch-overhead explanation is then wrong.")

json.dump(dict(device=DEVICE, gpu=(torch.cuda.get_device_name(0)
                                  if DEVICE == "cuda" else None),
               threads=N_THREADS, torch=torch.__version__,
               warmup=WARMUP, reps=REPS, bootstrap_resamples=BOOT,
               instance=dict(U=U, M=M, Nb=NB), unit="milliseconds",
               ablation_flag_defaults={k: bool(v) for k, v in flags.items()},
               params=params,
               descriptives={n: desc(samp[n]) for n in NAMES},
               raw_samples={n: samp[n].tolist() for n in NAMES},
               position_effect=by_pos,
               position_index={n: position[n].tolist() for n in NAMES},
               paired=stats, batch_sweep=sweep),
          open(Q1 / "Cell220G4b_latency_paired.json", "w"), indent=2)
print(f"\nsaved: {Q1/'Cell220G4b_latency_paired.json'}")
print("Cell G4b done")
