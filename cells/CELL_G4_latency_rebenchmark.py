# ============================================================
# Cell G4 — CONTROLLED LATENCY RE-BENCHMARK
#
# WHY TABLE VII'S LATENCY COLUMN IS LABELLED PROVISIONAL
#   The original timing run has three defects a reviewer will find:
#     (a) each method was timed in its own pass, so if the Colab host was
#         throttled part-way through, whichever method ran later is penalised;
#     (b) no warm-up, so the first method absorbs cuDNN autotuning, kernel
#         compilation and allocator growth;
#     (c) thread count was left to the runtime default and never recorded.
#   One symptom is already in the paper: the message-free ablation times
#   SLOWER than the full model, which cannot be right, since it does strictly
#   less work. That inversion is the signature of (a) or (b), not a real cost.
#
# WHAT IS TIMED, AND WHY THE STAGE SPLIT IS DIFFERENT FROM MY FIRST DRAFT
#   I checked the extracted model code before writing this. All three
#   architectures take the SAME argument -- a normalized gain tensor of shape
#   (B, U, M, Nb) -- and there is no separate feature-construction stage in the
#   pipeline at all: the proposed model computes its coverage statistics and
#   its seven beam features INSIDE forward (_coverage and _beam_features),
#   while the MLP and CNN consume the tensor directly. So timing a
#   hand-written feature builder, as a first draft of this cell did, would have
#   measured code that is not in the deployed path and would have credited the
#   proposed model's feature cost to nothing.
#
#   The honest decomposition is therefore:
#     1. forward, per method        -- where the architectures actually differ
#     2. _coverage + _beam_features -- the proposed model's internal share,
#                                      measured by calling those methods
#     3. refinement                 -- argsort to the beam budget plus the PF
#                                      association loop, IDENTICAL for all
#                                      three, so it is timed once and reported
#                                      as a shared additive constant
#
#   The input tensor is prepared ONCE, outside every timed region, and the
#   identical tensor is given to all three models. Its numerical values cannot
#   affect timing (shape and dtype are what cost time), so the exact
#   normalisation constant is irrelevant to the comparison; this also means the
#   cell does not need to know it.
#
# CONTROLS
#   - torch.set_num_threads(1), recorded in the output
#   - 20 warm-up iterations per method, discarded
#   - methods INTERLEAVED round-robin: every repetition times all three back to
#     back, so host drift hits them equally
#   - median and IQR, not mean: timing has a long right tail from the
#     scheduler, and the mean tracks the tail rather than the typical cost
#
# This cell changes NO accuracy number. It replaces one column and settles
# whether the message-free inversion survives proper controls.
#
# Cost: ~10 minutes. Needs the model classes defined in the session.
# ============================================================

import json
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
WARMUP = 20
REPS = 60
NOISE_VAR = 1e-9
B_RF = 8

torch.set_num_threads(N_THREADS)
torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"device        : {DEVICE}")
print(f"torch threads : {torch.get_num_threads()}")
print(f"torch version : {torch.__version__}")
if DEVICE == "cuda":
    print(f"gpu           : {torch.cuda.get_device_name(0)}")

# ------------------------------------------------------------------
# WHERE THE MODEL CLASSES COME FROM
#   Preferred: the released module src/models/, cloned from the public
#   repository. It is self-contained (its only imports are torch and math, and
#   every constant it needs is defined at its own top), it is the code a
#   reviewer would run, and using it means this timing measures the released
#   artifact rather than whatever happens to be live in the kernel.
#   Fallback: classes already defined in this session.
# ------------------------------------------------------------------
import subprocess
import sys

WANTED = ["JointDecGATv14Batch", "MatchedPooledMLP", "MatchedCNN2D",
          "JointDecGATv14Ablation"]
REPO = "https://github.com/Shafe-Ul-Alam/mmwave-coordination-characterization"
REPO_DIR = Path("/content/mmwave_release")

CLASSES, source = {}, None
if not REPO_DIR.exists():
    print(f"\ncloning {REPO} ...")
    r = subprocess.run(["git", "clone", "--depth", "1", "-q", REPO,
                        str(REPO_DIR)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  clone failed: {r.stderr.strip()[:300]}")

src_dir = REPO_DIR / "src"
if src_dir.exists():
    sys.path.insert(0, str(src_dir))
    try:
        import models as released_models
        for a in WANTED:
            if hasattr(released_models, a):
                CLASSES[a] = getattr(released_models, a)
        source = f"released module {src_dir}"
    except Exception as e:
        print(f"  import from the release failed: {e}")

if not CLASSES:
    for a in WANTED:
        if a in globals():
            CLASSES[a] = globals()[a]
    source = "classes already defined in this session"

assert "JointDecGATv14Batch" in CLASSES, (
    "Could not obtain the model classes. Either the clone failed (check the "
    "message above and network access) or the model-definition cells have not "
    "been run in this session. Send the output back and I will embed the "
    "definitions directly in the cell instead.")

skipped = [a for a in WANTED if a not in CLASSES]
print(f"\nmodel source  : {source}")
if skipped:
    print(f"not available, skipped: {skipped}")

# the ablation takes a flag in its constructor in some revisions; try the
# plain call first and report rather than guess
models, param_counts = {}, {}
for a, cls in CLASSES.items():
    try:
        m = cls()
    except TypeError as e:
        print(f"  {a}: constructor needs arguments ({e}); skipped")
        continue
    models[a] = m.to(DEVICE).eval()
    param_counts[a] = sum(p.numel() for p in m.parameters())
    print(f"  built {a:26} {param_counts[a]:,} params")

NAMES = list(models)
assert NAMES, "no model could be instantiated"

print("\nNOTE: these are RANDOMLY INITIALISED weights. Latency depends on")
print("architecture, shapes and dtype, not on learned values, so loading")
print("checkpoints would not change a single timing -- and not loading them")
print("removes any dependence on checkpoint file naming.")

# ------------------------------------------------------------------
# one fixed input batch, built once, outside all timing
# ------------------------------------------------------------------
files = sorted(TEST.glob("g_*.npy"))
need = REPS + WARMUP
assert len(files) >= need, f"need {need} test groups, found {len(files)}"
raw = [np.load(f).astype(np.float32) for f in files[:need]]
U, M, NB = raw[0].shape
print(f"\ninstance: U={U}, M={M}, Nb={NB}   batch size 1 (per-decision latency)")

# (B, U, M, Nb). A fixed scale keeps the values in a benign range so nothing
# overflows to inf in float32; the particular constant is irrelevant because
# shape and dtype determine cost, not magnitude.
scale = max(float(max(g.max() for g in raw)), 1e-30)
tensors = [torch.from_numpy((g / scale)[None].astype(np.float32)).to(DEVICE)
           for g in raw]
assert all(torch.isfinite(t).all() for t in tensors[:5]), "input not finite"
print(f"input scaled by {scale:.3e}; values in "
      f"[{float(tensors[0].min()):.3e}, {float(tensors[0].max()):.3e}]")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def refine(G, active):
    """Shared post-processing: PF association over the selected beams."""
    SE = np.log2(1.0 + np.maximum(G, 0.0) / NOISE_VAR)
    e = np.stack([SE[:, m, active[m]].max(1) for m in range(M)], 1)
    assoc = e.argmax(1)
    for _ in range(2):                      # SCORING_PF_ITERATIONS, as deployed
        load = np.bincount(assoc, minlength=M).astype(np.float64)
        assoc = (e / np.maximum(load, 1.0)[None, :]).argmax(1)
    return assoc


# ------------------------------------------------------------------
# warm-up
# ------------------------------------------------------------------
print(f"\nwarm-up: {WARMUP} iterations per method (discarded)")
with torch.no_grad():
    for i in range(WARMUP):
        for a in NAMES:
            models[a](tensors[i])
        sync()

# ------------------------------------------------------------------
# interleaved forward timing
# ------------------------------------------------------------------
fwd = {a: [] for a in NAMES}
print(f"forward timing: {REPS} repetitions, methods interleaved round-robin")
with torch.no_grad():
    for r in range(REPS):
        x = tensors[WARMUP + r]
        for a in NAMES:
            sync()
            t0 = time.perf_counter()
            models[a](x)
            sync()
            fwd[a].append((time.perf_counter() - t0) * 1e3)
        if (r + 1) % 20 == 0:
            print(f"  {r+1}/{REPS}")

# ------------------------------------------------------------------
# the proposed model's internal share
# ------------------------------------------------------------------
internal = {}
gnn = models.get("JointDecGATv14Batch")
if gnn is not None and hasattr(gnn, "_coverage"):
    cov, feat = [], []
    with torch.no_grad():
        for r in range(REPS):
            x = tensors[WARMUP + r]
            sync(); t0 = time.perf_counter()
            power, overlap = gnn._coverage(x)
            sync(); t1 = time.perf_counter()
            gnn._beam_features(x, power, overlap)
            sync(); t2 = time.perf_counter()
            cov.append((t1 - t0) * 1e3); feat.append((t2 - t1) * 1e3)
    internal = {"_coverage": cov, "_beam_features": feat}

# ------------------------------------------------------------------
# shared refinement, timed once
# ------------------------------------------------------------------
ref = []
with torch.no_grad():
    out = models[NAMES[0]](tensors[WARMUP])
beam = (out[0] if isinstance(out, (tuple, list)) else out)
beam = beam.detach().float().cpu().numpy()[0]
for r in range(REPS):
    G = raw[WARMUP + r]
    active = [np.argsort(-beam[m])[:B_RF].tolist() for m in range(M)]
    t0 = time.perf_counter()
    refine(G, active)
    ref.append((time.perf_counter() - t0) * 1e3)


def q(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p25=float(np.percentile(v, 25)),
                p75=float(np.percentile(v, 75)), mean=float(v.mean()),
                std=float(v.std(ddof=1)), n=len(v))


summary = {a: q(v) for a, v in fwd.items()}
refq = q(ref)
intq = {k: q(v) for k, v in internal.items()}

print("\n" + "=" * 84)
print(f"FORWARD LATENCY PER DECISION, ms   ({N_THREADS} thread, {DEVICE}, "
      f"interleaved, {REPS} reps)")
print("=" * 84)
print(f"{'method':28}{'median':>10}{'IQR':>22}{'mean':>10}{'params':>12}")
for a in NAMES:
    s = summary[a]
    print(f"{a:28}{s['median']:10.3f}  [{s['p25']:8.3f},{s['p75']:8.3f}]  "
          f"{s['mean']:10.3f}{param_counts.get(a,0):12,}")

print(f"\nshared refinement (identical for every method): "
      f"{refq['median']:.3f} ms median "
      f"[{refq['p25']:.3f},{refq['p75']:.3f}]")

if intq:
    print("\nproposed model, internal share of its own forward:")
    tot = summary["JointDecGATv14Batch"]["median"]
    for k, s in intq.items():
        print(f"  {k:20}{s['median']:8.3f} ms   "
              f"{100*s['median']/max(tot,1e-9):5.1f}% of forward")
    rest = tot - sum(s["median"] for s in intq.values())
    print(f"  {'everything else':20}{rest:8.3f} ms   "
          f"{100*rest/max(tot,1e-9):5.1f}% of forward")
    print("    (message rounds, beam attention layers and the two heads)")

print("\nRELATIVE TO THE PROPOSED MODEL (forward only)")
base = summary["JointDecGATv14Batch"]["median"]
for a in NAMES:
    if a == "JointDecGATv14Batch":
        continue
    d = summary[a]["median"]
    print(f"  {a:28}{d/base:8.2f}x  ({100*(d-base)/base:+7.1f}%)")

print("\nEND-TO-END (forward + shared refinement)")
for a in NAMES:
    print(f"  {a:28}{summary[a]['median'] + refq['median']:8.3f} ms")

print("\nTHE QUESTION THIS CELL EXISTS TO SETTLE")
abl = summary.get("JointDecGATv14Ablation")
if abl:
    verdict = ("STILL slower -- the inversion is real and needs explaining"
               if abl["median"] > base else
               "now FASTER than the full model, as it must be")
    print(f"  message-free ablation vs full model: {abl['median']:.3f} vs "
          f"{base:.3f} ms  ->  {verdict}")
    print("  The ablation does strictly less work (no message rounds), so if")
    print("  it still times slower under these controls, the cause is not")
    print("  measurement noise and the paper must say what it is.")
else:
    print("  the message-free ablation was not available in this session, so")
    print("  the reported inversion could not be rechecked here")

print("\n  If the three methods differ by less than the IQR, the honest")
print("  statement is that they are latency-equivalent at this problem size")
print("  and architecture choice is not a latency argument either way.")

json.dump(dict(device=DEVICE, threads=N_THREADS, torch=torch.__version__,
               warmup=WARMUP, reps=REPS, interleaved=True, batch_size=1,
               instance=dict(U=U, M=M, Nb=NB), unit="milliseconds",
               weights="randomly initialised (latency is weight-independent)",
               forward=summary, shared_refinement=refq,
               proposed_internal=intq, params=param_counts,
               skipped_models=skipped),
          open(Q1 / "Cell220G4_latency_controlled.json", "w"), indent=2)
print(f"\nsaved: {Q1/'Cell220G4_latency_controlled.json'}")
print("Cell G4 done")
