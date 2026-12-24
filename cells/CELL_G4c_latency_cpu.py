# ============================================================
# Cell G4c — THE SAME CONTROLLED HARNESS, ON CPU
#
# WHY THIS IS NEEDED BEFORE THE PAPER CAN BE REWRITTEN
#   Table VII's latency column is CPU wall-clock. G4b re-measured everything
#   properly but on a T4 GPU, and the result does not merely sharpen the old
#   numbers -- it reverses their conclusion:
#
#       paper (CPU, uncontrolled) : CNN 2880.6 ms vs proposed 23.1 ms
#                                   -> "the CNN's advantage costs two orders
#                                       of magnitude in latency"
#       G4b   (GPU, controlled)   : CNN   2.565 ms vs proposed 15.182 ms
#                                   -> the CNN is 5.9x FASTER
#
#   Both can be true, because the two architectures are bound by different
#   things. The batch sweep in G4b already showed the proposed model's
#   per-decision cost falling 29.8x from batch 1 to batch 32, which is the
#   signature of fixed per-call overhead (kernel launch, Python dispatch),
#   while the CNN stayed flat (1.381 -> 1.228 ms), the signature of being
#   genuinely arithmetic-bound. An arithmetic-bound convolution stack with
#   64-104 channels over a 181x64 map is exactly what one CPU thread handles
#   worst and a GPU handles easily.
#
#   So the honest claim is not a single latency ranking. It is that the
#   ordering depends on the deployment: hardware and batching change which
#   model is cheaper. To write that, the paper needs both devices measured
#   under the SAME harness. G4b supplied the GPU half; this supplies the CPU
#   half.
#
# IDENTICAL METHODOLOGY TO G4b
#   randomised interleaving, warm-up, one thread, raw samples kept, paired
#   bootstrap CI and sign-flip permutation test, and the identical-computation
#   control that calibrates the noise floor.
#
# ONE DIFFERENCE: fewer repetitions. The CNN is expected to take seconds per
# decision on one CPU thread, so REPS is 40 rather than 200 and the batch
# sweep is shortened. The control still validates the harness at that sample
# size, and if it does not, the output will say so.
#
# Cost: ~5-8 minutes, dominated by the CNN. Runs on CPU even if a GPU is
# attached -- that is the point.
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

DEVICE = "cpu"                    # forced: this cell exists to measure CPU
N_THREADS = 1
WARMUP = 5
REPS = 40
BOOT = 20000
BATCHES = [1, 4, 16]
RNG = np.random.default_rng(20261113)

torch.set_num_threads(N_THREADS)
torch.manual_seed(0)
print(f"device {DEVICE} (forced) | threads {torch.get_num_threads()} | "
      f"torch {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()} -- deliberately unused")

REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                    str(REPO_DIR)], check=False)
sys.path.insert(0, str(REPO_DIR / "src"))
import models as RM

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

files = sorted(TEST.glob("g_*.npy"))
need = REPS + WARMUP
assert len(files) >= need, f"need {need} groups, found {len(files)}"
raw = [np.load(f).astype(np.float32) for f in files[:need]]
U, M, NB = raw[0].shape
scale = max(float(max(g.max() for g in raw)), 1e-30)
ten = [torch.from_numpy((g / scale)[None].astype(np.float32)) for g in raw]
print(f"\ninstance U={U}, M={M}, Nb={NB}")

print(f"\nwarm-up {WARMUP} per method (the CNN dominates; this may take a "
      f"minute)")
with torch.no_grad():
    for i in range(WARMUP):
        for n in NAMES:
            models[n](ten[i])

print(f"timing  {REPS} reps, randomised interleaving, raw samples kept")
samp = {n: [] for n in NAMES}
with torch.no_grad():
    for r in range(REPS):
        x = ten[WARMUP + r]
        order = list(NAMES)
        RNG.shuffle(order)
        for n in order:
            t0 = time.perf_counter()
            models[n](x)
            samp[n].append((time.perf_counter() - t0) * 1e3)
        if (r + 1) % 10 == 0:
            print(f"  {r+1}/{REPS}")
samp = {n: np.asarray(v) for n, v in samp.items()}


def desc(v):
    return dict(median=float(np.median(v)), mean=float(v.mean()),
                sd=float(v.std(ddof=1)), p5=float(np.percentile(v, 5)),
                p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)),
                p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()), n=int(len(v)))


print("\n" + "=" * 92)
print(f"FORWARD LATENCY ON CPU, ms   (1 thread, batch 1, {REPS} reps)")
print("=" * 92)
print(f"{'method':26}{'median':>11}{'mean':>11}{'sd':>10}"
      f"{'5th':>11}{'95th':>11}")
for n in NAMES:
    d = desc(samp[n])
    print(f"{n:26}{d['median']:11.2f}{d['mean']:11.2f}{d['sd']:10.2f}"
          f"{d['p5']:11.2f}{d['p95']:11.2f}")


def paired(a, b, label):
    d = a - b
    n = len(d)
    bs = np.array([d[RNG.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    obs = abs(d.mean())
    signs = RNG.choice([-1.0, 1.0], size=(BOOT, n))
    p = max((np.abs((signs * d).mean(axis=1)) >= obs).mean(), 1.0 / BOOT)
    dz = d.mean() / (d.std(ddof=1) + 1e-12)
    print(f"  {label:38} diff {d.mean():+10.2f} ms  "
          f"CI [{lo:+9.2f},{hi:+9.2f}]  p={p:.5f}  d_z={dz:+.2f}")
    return dict(mean_diff=float(d.mean()), ci=[float(lo), float(hi)],
                p=float(p), dz=float(dz), n=n)


print("\nPAIRED COMPARISONS")
stats = {}
stats["control_same_computation"] = paired(
    samp["Ablation, all flags on"], samp["Proposed (full)"],
    "CONTROL: identical computation")
stats["messages_cost"] = paired(
    samp["Ablation, all flags on"], samp["Ablation, no messages"],
    "message passing on - off")
stats["cnn_vs_proposed"] = paired(
    samp["Matched CNN"], samp["Proposed (full)"], "CNN - proposed")
stats["mlp_vs_proposed"] = paired(
    samp["Matched MLP"], samp["Proposed (full)"], "MLP - proposed")

c = stats["control_same_computation"]
ctrl_ok = c["ci"][0] <= 0 <= c["ci"][1]
print(f"\ncontrol CI contains zero: {ctrl_ok}  "
      + ("-> harness validated at this sample size"
         if ctrl_ok else "-> HARNESS SUSPECT, treat the rest as unsafe"))

print("\nBATCH SWEEP ON CPU — per-decision ms")
sweep = {}
big = np.stack([g / scale for g in raw[:max(BATCHES)]]).astype(np.float32)
BUDGET_MS = 20000      # per-method ceiling for the whole sweep
for n in NAMES:
    row, spent = {}, 0.0
    with torch.no_grad():
        for B in BATCHES:
            if spent > BUDGET_MS:
                print(f"  {n:26}stopped after B={max(row)} "
                      f"(time budget reached; CPU cost scales with batch here)")
                break
            x = torch.from_numpy(big[:B])
            t0 = time.perf_counter()
            models[n](x)                              # warm this shape
            first = (time.perf_counter() - t0) * 1e3
            spent += first
            reps = 5 if first < 1000 else 2           # few reps when expensive
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                models[n](x)
                dt = (time.perf_counter() - t0) * 1e3
                ts.append(dt); spent += dt
            row[B] = float(np.median(ts) / B)
    sweep[n] = row
    if row:
        print(f"  {n:26}" + "".join(f"B={B:<3}{row[B]:10.2f}  "
                                    for B in sorted(row)))

print("\n" + "=" * 92)
print("WHAT THIS SETTLES")
print("=" * 92)
cnn = desc(samp["Matched CNN"])["median"]
prop = desc(samp["Proposed (full)"])["median"]
print(f"  CPU : CNN {cnn:.1f} ms vs proposed {prop:.1f} ms  "
      f"-> CNN is {cnn/prop:.1f}x the proposed model")
print(f"  GPU : CNN 2.565 ms vs proposed 15.182 ms  "
      f"-> CNN is 0.17x (G4b, same harness)")
if cnn > prop:
    print("\n  The ordering REVERSES between CPU and GPU. The paper cannot")
    print("  state a latency ranking without naming the device and the batch")
    print("  size. The mechanism is in the batch sweeps: the proposed model is")
    print("  bound by fixed per-call overhead and amortises with batching; the")
    print("  CNN is arithmetic-bound and does not. One CPU thread is the worst")
    print("  case for the CNN and the GPU is its best.")
else:
    print("\n  The ordering does NOT reverse, so the GPU result in G4b was not")
    print("  a device effect and the earlier CPU number was simply wrong.")
print("\n  Either way the old claim -- 'the CNN's advantage costs two orders")
print("  of magnitude in latency' -- is not supportable as a general")
print("  statement, and the 125x ratio is withdrawn.")

json.dump(dict(device="cpu", threads=N_THREADS, torch=torch.__version__,
               cuda_available=bool(torch.cuda.is_available()),
               warmup=WARMUP, reps=REPS, bootstrap_resamples=BOOT,
               instance=dict(U=U, M=M, Nb=NB), unit="milliseconds",
               params=params,
               descriptives={n: desc(samp[n]) for n in NAMES},
               raw_samples={n: samp[n].tolist() for n in NAMES},
               paired=stats, control_ci_contains_zero=bool(ctrl_ok),
               batch_sweep=sweep),
          open(Q1 / "Cell220G4c_latency_cpu.json", "w"), indent=2)
print(f"\nsaved: {Q1/'Cell220G4c_latency_cpu.json'}")
print("Cell G4c done")
