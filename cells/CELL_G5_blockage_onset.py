# ============================================================
# CELL G5 — BLOCKAGE *ONSET* PREDICTION, EVALUATED AS AN EVENT TASK
#
# The problem with Table XI as it stands
#   Every DeepSense number in the paper is a per-window classification of
#   "is this window blocked". Because blockage persists for many consecutive
#   frames, a predictor that simply reports the CURRENT state scores very
#   well on that task while predicting nothing. The paper already concedes
#   this by reporting the reactive-baseline AUC alongside the model, but a
#   per-window metric cannot separate the two cleanly.
#
#   What a beam-management system actually needs is the ONSET: the transition
#   from unblocked to blocked, detected before it happens, with enough lead
#   time to switch beams. That is a rare-event detection problem and needs
#   event metrics.
#
# What this cell measures, on the SAME corrected splits as Cell E5
#   (1) PR-AUC on onset labels, restricted to windows that are currently
#       UNBLOCKED. Restricting the evaluation set is the whole point: it
#       removes the trivially-predictable "still blocked" windows that
#       inflate every number in Table XI.
#   (2) Event recall: fraction of true onset EVENTS flagged at least once
#       inside the warning horizon, not fraction of frames.
#   (3) False alarms per 1,000 unblocked frames, at the operating point
#       chosen on validation.
#   (4) Warning lead time: how many frames before the transition the first
#       correct alarm fires.
#
# Baselines it must beat to mean anything
#   - persistence      : predict "onset next" iff currently blocked
#                        (the null model; on onset-restricted data it is
#                         structurally near-useless, which is the point)
#   - trend            : predict onset from the slope of best-beam power
#                        over the window. This is the baseline that matters:
#                        a falling received power is the obvious hand-crafted
#                        precursor, and a learned model must beat it.
#   - current power    : predict onset from the latest best-beam power alone.
#
# If the GRU does not beat the trend baseline, the honest conclusion is that
# the sequence model adds nothing over a two-tap slope detector, and the
# paper should say so. This cell is designed so that outcome is reportable.
#
# Self-contained, mirrors E5's loader exactly so differences are attributable
# to the task definition rather than the data handling.
#
# Cost: ~15-25 minutes on GPU.
# ============================================================

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve)

BASE = "/content/drive/MyDrive/Thesis"
OUT = Path(BASE) / "deepsense_corrected"; OUT.mkdir(parents=True, exist_ok=True)
SCEN = ["s18", "s20", "s21"]

W = 8                 # window length, as E5
HORIZON = 5           # an onset within the next HORIZON frames counts as positive
BLOCK = 2000
PURGE = W + HORIZON   # must cover the longest label reach
SEEDS, EPOCHS, BATCH = [0, 1, 2], 25, 512
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV)
print(f"W={W}, warning horizon={HORIZON} frames, purge={PURGE}")


# ---------------- model: E5's GRU, unchanged ----------------
class GRU(nn.Module):
    def __init__(s, d_in=64, d_h=32):
        super().__init__()
        s.gru = nn.GRU(d_in, d_h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(d_h, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(s, x):
        _, h = s.gru(x)
        return s.head(h[-1]).squeeze(-1)


def predict(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.sigmoid(
                m(torch.tensor(X[i:i+8192], device=DEV))).cpu().numpy())
    return np.concatenate(out)


def train_gru(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = GRU().to(DEV)
    pw = torch.tensor([(1 - ytr.mean()) / max(ytr.mean(), 1e-6)], device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = torch.tensor(Xtr, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    best = (-1.0, None)
    for _ in range(EPOCHS):
        m.train(); perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i+BATCH]
            opt.zero_grad(); lf(m(Xt[b]), yt[b]).backward(); opt.step()
        # model selection on PR-AUC, not F1: the task is rare-event
        ap = average_precision_score(yva, predict(m, Xva)) if yva.sum() else 0.0
        if ap > best[0]:
            best = (ap, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])
    return m


# ---------------- data, identical handling to E5 ----------------
def load_raw(s):
    d = np.load(f"{BASE}/deepsense_{s}/dataset_{s}.npz", allow_pickle=True)
    P, y = d["power"], d["label"]
    valid = np.isfinite(P).all(1)
    P = np.clip(np.where(valid[:, None], P, 1.0), 1e-6, None)
    return P, y.astype(np.int8), valid


def split_frames(n, seed=42):
    bid = np.arange(n) // BLOCK
    nb = bid.max() + 1
    order = np.random.default_rng(seed).permutation(nb)
    ntr, nva = int(0.7 * nb), int(0.15 * nb)
    lab = np.empty(nb, dtype=np.int8)
    lab[order[:ntr]] = 0; lab[order[ntr:ntr+nva]] = 1; lab[order[ntr+nva:]] = 2
    fl = lab[bid]
    keep = np.ones(n, dtype=bool)
    for c in np.flatnonzero(np.diff(fl) != 0):
        keep[max(0, c-PURGE+1): min(n, c+PURGE+1)] = False
    return fl, keep


def onset_labels(y):
    """onset[t] = 1 iff frame t is the first blocked frame of a blocked run."""
    o = np.zeros(len(y), np.int8)
    o[1:] = ((y[1:] == 1) & (y[:-1] == 0)).astype(np.int8)
    return o


def build(P, y, onset, fl, keep, valid, which):
    """Onset-prediction windows, restricted to CURRENTLY UNBLOCKED frames.

    Returns X (window of power), Y (onset within next HORIZON), T (frame index),
    and the event id each positive window belongs to, so recall can be computed
    per EVENT rather than per frame.
    """
    ev_id = np.cumsum(onset) * onset        # 0 for non-onset, 1..K at onsets
    X, Y, T, E = [], [], [], []
    n = len(y)
    for t in range(W, n - HORIZON):
        sl = slice(t - W, t + HORIZON + 1)
        if not (keep[sl].all() and valid[sl].all()):
            continue
        if not (fl[sl] == which).all():
            continue
        if y[t - 1] == 1:                   # already blocked -> not an onset task
            continue
        fut = onset[t: t + HORIZON + 1]
        lab = int(fut.any())
        X.append(P[t - W:t]); Y.append(lab); T.append(t)
        E.append(int(ev_id[t: t + HORIZON + 1].max()) if lab else 0)
    return (np.asarray(X, np.float32), np.asarray(Y, np.int8),
            np.asarray(T), np.asarray(E))


def event_metrics(Y, E, T, score, thr):
    """Event recall, false alarms per 1,000 frames, and median lead time."""
    alarm = score >= thr
    pos_events = set(E[Y == 1]) - {0}
    hit = {e for e in pos_events if alarm[(E == e) & (Y == 1)].any()}
    # lead time: for each hit event, the earliest alarming window's distance
    # to the onset frame
    leads = []
    for e in hit:
        m = (E == e) & (Y == 1) & alarm
        # the largest labelled window index for this event IS the onset frame:
        # window t is positive for t in [f-HORIZON, f], so max(t) == f
        onset_frame = T[(E == e) & (Y == 1)].max()
        leads.append(onset_frame - T[m].min())
    neg = Y == 0
    fa = alarm[neg].sum() / max(neg.sum(), 1) * 1000.0
    return dict(n_events=len(pos_events), events_hit=len(hit),
                event_recall=len(hit) / max(len(pos_events), 1),
                false_alarms_per_1000_unblocked_frames=float(fa),
                median_lead_frames=float(np.median(leads)) if leads else float("nan"),
                mean_lead_frames=float(np.mean(leads)) if leads else float("nan"))


def thr_at_budget(Yva, sva, budget_per_1000=10.0):
    """Operating point chosen on VALIDATION at a fixed false-alarm budget.
    Choosing it on validation is what makes the test-set false-alarm rate a
    prediction rather than a fit."""
    neg = sva[Yva == 0]
    if len(neg) == 0:
        return 0.5
    if np.ptp(neg) == 0:
        # a constant score carries no information; it must not be allowed to
        # alarm on everything just because score >= its own single value.
        return float("inf")
    return float(np.quantile(neg, 1.0 - budget_per_1000 / 1000.0))


RAW, SPLIT = {}, {}
print()
for s in SCEN:
    P, y, valid = load_raw(s)
    fl, keep = split_frames(len(y))
    RAW[s] = (P, y, valid, onset_labels(y))
    SPLIT[s] = (fl, keep)
    o = RAW[s][3]
    print(f"{s}: {len(y):7,} frames | blocked {y[valid].mean()*100:5.2f}% | "
          f"onset events {int(o.sum()):4d} | "
          f"mean blocked run {y[valid].sum()/max(o.sum(),1):5.1f} frames")

print("\nNote the last column: a blocked run lasts many frames, so a per-window")
print("'is blocked' metric is dominated by continuation, not detection. That is")
print("what this cell removes.\n")

rows = []
t0 = time.time()
for held in SCEN:
    src = [q for q in SCEN if q != held]

    # ---- scale: strict source-only, the conservative protocol from E5 ----
    vals = []
    for q in src:
        Pq, yq, vq, _ = RAW[q]; flq, kq = SPLIT[q]
        m = (flq == 0) & kq & vq
        vals.append(np.median(Pq[m].max(1)))
    scale = float(np.mean(vals))

    Xtr, Ytr, Xva, Yva = [], [], [], []
    for q in src:
        Pq, yq, vq, oq = RAW[q]; flq, kq = SPLIT[q]
        Pn = Pq / scale
        a = build(Pn, yq, oq, flq, kq, vq, 0)
        b = build(Pn, yq, oq, flq, kq, vq, 1)
        Xtr.append(np.log10(a[0])); Ytr.append(a[1])
        Xva.append(np.log10(b[0])); Yva.append(b[1])
    Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr)
    Xva = np.concatenate(Xva); Yva = np.concatenate(Yva)
    mu, sd = Xtr.mean(), Xtr.std() + 1e-8
    z = lambda X: ((X - mu) / sd).astype(np.float32)

    Pt, yt, vt, ot = RAW[held]; flt, kt = SPLIT[held]
    Pn = Pt / scale
    Xte, Yte, Tte, Ete = build(Pn, yt, ot, flt, kt, vt, 2)
    Xte_l = np.log10(Xte)

    print(f"{held}: train {len(Ytr):6,} ({Ytr.sum()} pos) | "
          f"val {len(Yva):6,} ({Yva.sum()} pos) | "
          f"test {len(Yte):6,} ({Yte.sum()} pos, "
          f"{len(set(Ete[Yte==1])-{0})} events)")
    if Yte.sum() == 0 or len(Ytr) == 0 or Ytr.sum() == 0:
        print(f"   SKIPPED: no onset positives survive the split for {held}")
        continue

    # ---------------- baselines, no training ----------------
    best_now = Xte_l[:, -1, :].max(1)                       # current best power
    slope = Xte_l[:, -1, :].max(1) - Xte_l[:, 0, :].max(1)  # falling power
    base = {
        "current_power": -best_now,       # lower power -> onset imminent
        "trend_slope":   -slope,          # steeper fall -> onset imminent
        "persistence":   np.zeros(len(Yte)),  # structurally uninformative here
    }
    # validation copies, for threshold selection on the same statistic
    base_va = {
        "current_power": -Xva[:, -1, :].max(1),
        "trend_slope":   -(Xva[:, -1, :].max(1) - Xva[:, 0, :].max(1)),
        "persistence":   np.zeros(len(Yva)),
    }
    for name, s_te in base.items():
        thr = thr_at_budget(Yva, base_va[name])
        em = event_metrics(Yte, Ete, Tte, s_te, thr)
        rows.append(dict(held_out=held, method=name, seed=-1,
                         pr_auc=average_precision_score(Yte, s_te),
                         roc_auc=roc_auc_score(Yte, s_te) if Yte.std() else np.nan,
                         base_rate=float(Yte.mean()), **em))

    # ---------------- the learned model ----------------
    for seed in SEEDS:
        m = train_gru(z(Xtr), Ytr, z(Xva), Yva, seed)
        sva, ste = predict(m, z(Xva)), predict(m, z(Xte_l))
        thr = thr_at_budget(Yva, sva)
        em = event_metrics(Yte, Ete, Tte, ste, thr)
        rows.append(dict(held_out=held, method="GRU", seed=seed,
                         pr_auc=average_precision_score(Yte, ste),
                         roc_auc=roc_auc_score(Yte, ste) if Yte.std() else np.nan,
                         base_rate=float(Yte.mean()), **em))
    print(f"   done [{time.time()-t0:.0f}s]")

df = pd.DataFrame(rows)
df.to_csv(OUT / "deepsense_G5_onset.csv", index=False)

print("\n" + "=" * 90)
print("BLOCKAGE ONSET PREDICTION  (held-out scenario, onset-restricted windows)")
print("=" * 90)
if df.empty:
    print("no rows produced — send the output above back")
else:
    g = df.groupby(["held_out", "method"]).agg(
        pr_auc=("pr_auc", "mean"), base=("base_rate", "mean"),
        ev_recall=("event_recall", "mean"),
        fa_per_1k=("false_alarms_per_1000_unblocked_frames", "mean"),
        lead=("median_lead_frames", "mean"), n_ev=("n_events", "max"))
    print(g.round(4).to_string())

    print("\nLIFT OVER BASE RATE (PR-AUC / positive rate; 1.0 means no skill)")
    for held, sub in df.groupby("held_out"):
        br = sub.base_rate.iloc[0]
        line = f"  {held}:  base {br:.4f}  |  "
        for meth in ["persistence", "current_power", "trend_slope", "GRU"]:
            v = sub[sub.method == meth].pr_auc.mean()
            if not np.isnan(v):
                line += f"{meth} {v/br:5.2f}x  "
        print(line)

    print("\nTHE COMPARISON THAT DECIDES WHAT THE PAPER CAN CLAIM")
    for held, sub in df.groupby("held_out"):
        gru = sub[sub.method == "GRU"].pr_auc.mean()
        tr = sub[sub.method == "trend_slope"].pr_auc.mean()
        verdict = ("GRU beats the slope detector"
                   if gru > tr else "slope detector matches or beats the GRU")
        print(f"  {held}: GRU {gru:.4f} vs trend {tr:.4f}  ->  {verdict}")
    print("\n  If the slope detector wins on any scenario, Section IX must say")
    print("  that onset prediction on this data is captured by a two-tap")
    print("  power-trend feature and the sequence model is not doing the work.")
    print("  That is a publishable negative result, not a problem.")

json.dump(dict(W=W, horizon=HORIZON, purge=PURGE, block_frames=BLOCK,
               evaluation="onset-restricted: windows with y[t-1]=1 excluded",
               operating_point="validation false-alarm budget 10 per 1000 "
                               "unblocked frames",
               model_selection="validation PR-AUC",
               baselines=["persistence", "current_power", "trend_slope"],
               note="lead time and false-alarm rate are in FRAMES; converting "
                    "to seconds requires the DeepSense capture rate, which is "
                    "not recorded in the .npz and must be cited from the "
                    "dataset paper."),
          open(OUT / "deepsense_G5_protocol.json", "w"), indent=2)
print(f"\nsaved: {OUT/'deepsense_G5_onset.csv'}")
print("CELL G5 done")
