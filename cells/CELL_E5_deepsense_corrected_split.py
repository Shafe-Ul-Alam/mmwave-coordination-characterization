# ============================================================
# CELL E5 — DEEPSENSE WITH CORRECTED TEMPORAL SPLITTING,
#           PRESERVED TIMESTAMPS, AND A DECLARED NORMALISATION PROTOCOL
#
# Self-contained: rebuilds everything from the .npz files, so it does not
# depend on Cell E1/E2/E3/E4 having been run in this session. It reuses
# E1's exact model, optimiser and threshold-selection logic so that any
# change in the numbers is attributable to the protocol, not the model.
#
# ---------------------------------------------------------------
# THREE DEFECTS IN E1-E4 THAT THIS CELL FIXES
#
# (1) WINDOW OVERLAP ACROSS SPLIT BOUNDARIES
#     E1: windows(P, y) uses stride 1 with W=8, so neighbouring windows
#     share 7 raw frames. chunk_split(len(Y)) then partitions WINDOW
#     indices into blocks of 200 and assigns blocks at random. Every
#     chunk boundary landing across a split duplicates those 7 frames.
#       measured: s18 274/599 crossing boundaries -> 1,918 frames (1.60%)
#                 s20 134/288 -> 938 (1.63%) ; s21 46/99 -> 322 (1.61%)
#     Affects the IN-DOMAIN table only. Leave-one-scenario-out never
#     trains on the held-out scenario, so cross-site transfer is NOT
#     contaminated by this mechanism.
#
# (2) NORMALISATION TOUCHES THE TARGET DISTRIBUTION
#     E1: med = np.median(P.max(1)) is computed over the WHOLE scenario,
#     including held-out frames, and every window is divided by it. No
#     labels are involved, so this is not label leakage -- but for
#     cross-site evaluation it does read the target site's input
#     distribution. THIS is the one that bears on the 0.528 -> 0.948
#     headline, not defect (1).
#
# (3) INVALID ROWS WERE DROPPED AND THE REMAINDER CONCATENATED
#     E1: ok = np.isfinite(P).all(1); P, y = P[ok], y[ok]
#     Removing rows and closing the gap makes frames that were seconds
#     apart look adjacent, so a window can silently straddle a
#     discontinuity. Here the original index is preserved and any window
#     spanning a dropped frame is rejected.
# ============================================================

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, pandas as pd
from sklearn.metrics import (precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score)

BASE  = "/content/drive/MyDrive/Thesis"
OUT   = Path(BASE) / "deepsense_corrected"; OUT.mkdir(parents=True, exist_ok=True)
SCEN  = ["s18", "s20", "s21"]

W, H          = 8, 1          # identical to E1
BLOCK         = 2000          # split unit, in RAW FRAMES (E1 used 200 windows)
PURGE         = W + H         # frames dropped either side of a split boundary
SEEDS, EPOCHS, BATCH = [0, 1, 2], 20, 512
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV)


# ---------------- E1's model and training, unchanged ----------------
class GRU(nn.Module):
    def __init__(s, d_in=64, d_h=32):
        super().__init__()
        s.gru = nn.GRU(d_in, d_h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(d_h, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(s, x):
        _, h = s.gru(x)
        return s.head(h[-1]).squeeze(-1)


def best_f1(y, s):
    pr, rc, th = precision_recall_curve(y, s)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    i = np.argmax(f[:-1])
    return f[i], th[i]


def f1_at(y, s, thr):
    return precision_recall_fscore_support(y, (s >= thr).astype(int),
                                           average="binary", zero_division=0)[2]


def predict(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.sigmoid(
                m(torch.tensor(X[i:i + 8192], device=DEV))).cpu().numpy())
    return np.concatenate(out)


def train_gru(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = GRU().to(DEV)
    pw = torch.tensor([(1 - ytr.mean()) / max(ytr.mean(), 1e-6)], device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = torch.tensor(Xtr, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    best = (-1, None, 0.5)
    for _ in range(EPOCHS):
        m.train(); perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(); lf(m(Xt[b]), yt[b]).backward(); opt.step()
        f1, thr = best_f1(yva, predict(m, Xva))
        if f1 > best[0]:
            best = (f1, {k: v.clone() for k, v in m.state_dict().items()}, thr)
    m.load_state_dict(best[1])
    return m, best[2]


# ---------------- corrected loading: keep the original time axis -------------
def load_raw(s):
    """Return power, label and a validity mask on the ORIGINAL frame grid.
    Unlike E1, invalid frames are masked, not deleted, so no two frames that
    were far apart in time ever become adjacent."""
    d = np.load(f"{BASE}/deepsense_{s}/dataset_{s}.npz", allow_pickle=True)
    P, y = d["power"], d["label"]
    valid = np.isfinite(P).all(1)
    P = np.clip(np.where(valid[:, None], P, 1.0), 1e-6, None)
    return P, y.astype(np.int8), valid


def split_frames(n, seed=42):
    """Partition RAW FRAMES into contiguous blocks, assign blocks to
    train/val/test, then purge a margin around every label change so that
    no window of length W+H can straddle two splits."""
    bid = np.arange(n) // BLOCK
    nb = bid.max() + 1
    order = np.random.default_rng(seed).permutation(nb)
    ntr, nva = int(0.7 * nb), int(0.15 * nb)
    lab = np.empty(nb, dtype=np.int8)
    lab[order[:ntr]] = 0; lab[order[ntr:ntr + nva]] = 1; lab[order[ntr + nva:]] = 2
    fl = lab[bid]
    keep = np.ones(n, dtype=bool)
    for c in np.flatnonzero(np.diff(fl) != 0):
        keep[max(0, c - PURGE + 1): min(n, c + PURGE + 1)] = False
    return fl, keep


def windows_in_split(P, y, fl, keep, valid, which):
    """Windows whose ENTIRE support lies inside one split, contains no purged
    frame and no invalid frame."""
    X, Y, T = [], [], []
    for t in range(W, len(y) - H + 1):
        sl = slice(t - W, t + H)
        if not (keep[sl].all() and valid[sl].all()):      continue
        if not (fl[sl] == which).all():                   continue
        X.append(P[t - W:t]); Y.append(y[t + H - 1]); T.append(t)
    return (np.asarray(X, np.float32), np.asarray(Y, np.int8), np.asarray(T))


def shared_frames(Ta, Tb):
    """Count raw frames supporting a window in BOTH sets -- must be zero."""
    fa = set(); fb = set()
    for t in Ta: fa.update(range(t - W, t + H))
    for t in Tb: fb.update(range(t - W, t + H))
    return len(fa & fb)


# ---------------- build every scenario once, under both protocols ------------
RAW, SPLIT = {}, {}
for s in SCEN:
    P, y, valid = load_raw(s)
    fl, keep = split_frames(len(y))
    RAW[s] = (P, y, valid)
    SPLIT[s] = (fl, keep)
    tr = windows_in_split(P, y, fl, keep, valid, 0)
    te = windows_in_split(P, y, fl, keep, valid, 2)
    ov = shared_frames(tr[2], te[2])
    print(f"{s}: train {len(tr[1]):6d} | test {len(te[1]):6d} | "
          f"positive {y[valid].mean()*100:.2f}% | shared train/test frames = {ov}")
    assert ov == 0, f"{s}: split still leaks {ov} raw frames"

print("\nleakage audit passed: zero shared raw frames between train and test\n")


def scale_for(s, protocol, src_list):
    """The single number every window is divided by, per declared protocol."""
    P, y, valid = RAW[s]
    fl, keep = SPLIT[s]
    if protocol == "strict_source_only":
        # statistic from the SOURCE scenarios' TRAIN frames only
        vals = []
        for q in src_list:
            Pq, yq, vq = RAW[q]; flq, kq = SPLIT[q]
            m = (flq == 0) & kq & vq
            vals.append(np.median(Pq[m].max(1)))
        return float(np.mean(vals))
    if protocol == "target_calibration":
        # a short UNLABELLED calibration capture from the target's train region
        m = np.flatnonzero((fl == 0) & keep & valid)[:5000]
        return float(np.median(P[m].max(1)))
    raise ValueError(protocol)


# ---------------- leave-one-scenario-out, raw vs sorted, both protocols ------
rows = []
t0 = time.time()
for held in SCEN:
    src = [q for q in SCEN if q != held]
    for protocol in ["strict_source_only", "target_calibration"]:
        for repr_mode in ["raw", "sorted"]:

            def prep(s, scale):
                P, y, valid = RAW[s]; fl, keep = SPLIT[s]
                Pn = P / scale
                if repr_mode == "sorted":
                    Pn = np.sort(Pn, axis=1)[:, ::-1]
                return fl, keep, valid, Pn, y

            # ---- training pool: the two source scenarios ----
            Xtr, Ytr, Xva, Yva = [], [], [], []
            for q in src:
                sc = scale_for(q, "strict_source_only", src)   # sources: always own stats
                fl, keep, valid, Pn, y = prep(q, sc)
                a = windows_in_split(Pn, y, fl, keep, valid, 0)
                b = windows_in_split(Pn, y, fl, keep, valid, 1)
                Xtr.append(np.log10(a[0])); Ytr.append(a[1])
                Xva.append(np.log10(b[0])); Yva.append(b[1])
            Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr)
            Xva = np.concatenate(Xva); Yva = np.concatenate(Yva)

            mu, sd = Xtr.mean(), Xtr.std() + 1e-8
            z = lambda X: ((X - mu) / sd).astype(np.float32)

            # ---- held-out target ----
            sc = scale_for(held, protocol, src)
            fl, keep, valid, Pn, y = prep(held, sc)
            Xte, Yte, Tte = windows_in_split(Pn, y, fl, keep, valid, 2)
            Xte = np.log10(Xte)

            react = -Xte[:, -1, :].max(1)
            r_auc = roc_auc_score(Yte, react)

            for seed in SEEDS:
                m, thr = train_gru(z(Xtr), Ytr, z(Xva), Yva, seed)
                p = predict(m, z(Xte))
                rows.append(dict(
                    held_out=held, protocol=protocol, representation=repr_mode,
                    seed=seed, n_train=len(Ytr), n_test=len(Yte),
                    roc_auc=roc_auc_score(Yte, p),
                    pr_auc=average_precision_score(Yte, p),
                    f1=f1_at(Yte, p, thr),
                    react_roc_auc=r_auc,
                    positive_rate=float(Yte.mean())))
            a = np.mean([r["roc_auc"] for r in rows[-len(SEEDS):]])
            print(f"  {held} | {protocol:20} | {repr_mode:6} | "
                  f"AUC {a:.3f} | [{time.time()-t0:.0f}s]")

df = pd.DataFrame(rows)
df.to_csv(OUT / "deepsense_E5_corrected.csv", index=False)

# ---------------- report ----------------
print("\n" + "=" * 78)
print("CORRECTED CROSS-SITE AUC  (mean +/- std over 3 seeds)")
print("=" * 78)
piv = df.groupby(["protocol", "representation", "held_out"]).roc_auc.agg(["mean", "std"])
print(piv.round(4).to_string())

print("\nworst scenario mean per configuration (this is the number the paper")
print("must quote as 'worst case', NOT the S18 value):")
for (pr, rp), g in df.groupby(["protocol", "representation"]):
    mins = g.groupby("held_out").roc_auc.mean()
    print(f"  {pr:20} {rp:6} -> worst = {mins.min():.4f} ({mins.idxmin()})")

print("\nUNCORRECTED values currently in the manuscript (Table XI):")
print("  raw   : s18 0.528, s20 0.854, s21 0.888   (worst 0.528)")
print("  sorted: s18 0.948, s20 0.859, s21 0.855   (worst 0.855)")
print("\nIf strict_source_only differs materially from target_calibration,")
print("the strict rows become the zero-shot result and the calibrated rows")
print("are reported separately as calibration-assisted.")

json.dump(dict(block_frames=BLOCK, purge=PURGE, W=W, H=H,
               leakage_audit="zero shared raw frames (asserted)",
               protocols=["strict_source_only", "target_calibration"]),
          open(OUT / "deepsense_E5_protocol.json", "w"), indent=2)
print("\nCELL E5 done")
