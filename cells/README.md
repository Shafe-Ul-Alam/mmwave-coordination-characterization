# Re-run cells for the revised manuscript

Four Colab cells. Run them in this order — later ones depend on earlier
conclusions, and three manuscript claims are currently written conservatively
because these measurements do not exist yet.

All four cells are now generated from, or written against, the real notebook
source rather than assumed helper names. 220R and 220S are mechanical
transformations of Cells 220L and 220J respectively, so their internals are
byte-identical to the validated versions. E5 and 220T are self-contained and
reimplement only what they need, matching the originals exactly.

---

## 1. `CELL_220R_test_permutation_audit.py` — highest priority

**Cost:** ~20–30 min, inference only, no training.

**What it settles.** Cell 220L measured order sensitivity on the 200
*validation* groups, but the CNN's advantage is measured on the 300 *test*
groups. The manuscript therefore says only "the ranking reverses on the
validation split" and explicitly declines to decompose the test-set gap.
This cell measures both on the same split, with 5 independent permutation
draws per group instead of 1.

**What changes in the paper if it runs.** Section VIII-C currently reads:

> We decline to assert that, for two reasons: the two quantities are measured
> on different splits, and a coincidence of magnitudes is not a controlled
> decomposition.

With this cell's output that caveat can be replaced by a direct statement of
how much of the 0.0113 gap disappears under permutation. The cell prints that
fraction.

---

## 2. `CELL_E5_deepsense_corrected_split.py`

**Cost:** ~1–2 h (retrains the GRU, 3 seeds × 3 held-out × 2 representations
× 2 protocols).

**What it fixes.** Two confirmed protocol defects:

- *Window overlap across split boundaries.* Windows use stride 1 with `W=8`,
  so neighbours share 7 raw frames; the original splitter partitioned **window**
  indices, so each chunk boundary crossing a split duplicated those frames.
  Measured extent: 274/599 crossing boundaries in s18 (1,918 frames, 1.60 %),
  134/288 in s20 (1.63 %), 46/99 in s21 (1.61 %). This affects the **in-domain**
  table only — leave-one-scenario-out never trains on the held-out scenario,
  so the headline transfer result is not contaminated by this mechanism.
- *Normalisation touched the target distribution.* Per-scenario median peak
  power was computed over the whole scenario including held-out frames. No
  labels, so not label leakage — but not strict zero-shot either. **This is the
  one that bears on the transfer claim.**

The cell splits raw frames first, purges `W+H` frames at every boundary,
asserts zero shared frames between train and test, and reports the strict
source-only and the disclosed target-calibration protocols side by side.

**What changes in the paper.** Section IX-E currently reports 0.528 → 0.948
under the calibrated protocol. If the strict numbers differ materially, the
strict ones become the zero-shot result and the calibrated ones are reported
as calibration-assisted.

---

## 3. `CELL_220S_order_augmented_cnn.py`

**Cost:** ~2–3 h (retrains the CNN, 5 seeds).

**Now generated from the real Cell 220J**, not hand-written. Data, targets,
objective, optimiser, schedule, seeds, batch sizes and validation-selection
logic are byte-identical to the baseline the paper already reports. Exactly
three things differ:

1. `MODEL_NAMES` restricted to `MatchedCNN2D` — the pooled MLP is analytically
   permutation-invariant (220L measured exactly 1.0 on every metric), so
   augmenting it would change nothing.
2. `ORDER_AUGMENT` permutes the user axis of `batch_input` and of
   `batch_association_target` together, once per batch. Beam targets are
   per-BS and carry no user index, so they are untouched.
3. `RUN_ROOT` → `clean_cnn_order_augmented_v1`, so 220J's checkpoints survive.

**After it:** run 220K's test protocol and 220R against the new `RUN_ROOT`.
Report three rows — CNN (native), CNN (order-augmented), Proposed — with both
test efficiency and permutation sensitivity.

**Why it matters:** without this control a reviewer can fairly say we penalised
the CNN for a training choice rather than an architectural limit.

---

## 4. `CELL_220T_teacher_quality_and_epsilon.py`

**Cost:** ~5 min total (3 min for part A, 2 min for part B). No training.

**(A) Teacher optimality gap.** PF efficiency is normalised by Algorithm 1,
whose distance from the optimum is unknown — so the absolute level of every
reported efficiency is uninterpretable and η in Proposition 4 is unmeasured.
This enumerates the exact optimum on reduced instances (Nb = 10, B_RF = 2,
U = 20, M = 3 → 91,125 joint configurations, vectorised) and compares three
algorithms: popularity-only, popularity + swap (the deployed teacher), and
greedy on F_m (the algorithm Theorem 1 actually covers).

The teacher functions are reimplemented faithfully from Cell 220A, including
the documented popularity-tie fallback, so the gap measured is the gap of the
algorithm that actually produced your labels.

**Watch for this:** on synthetic gains with a comparable scale, greedy-on-F_m
came out *slightly ahead* of the deployed teacher, and the teacher hit the
exact optimum only about a quarter of the time. If that pattern survives on
your real data, the cleanest fix to the theory/implementation mismatch is to
adopt greedy-on-F_m as the teacher: it would make Theorem 1 apply *and*
improve the labels. Do not quote the synthetic numbers — they come from a
crude gain model and are only a reason to look.

**(B) Interference distribution.** Proposition 4 assumes a uniform bound
ε_u ≤ ε_max; Section VIII-A reports only a median, which cannot certify it.
This reports the 50th through 100th percentiles and the fraction above 1,
using the averaging model of eq. (4) — the same one the coupling diagnostic
uses.

---

## What is already corrected in the manuscript without re-running

These did not need new experiments and are done:

- Algorithm 1 rewritten to match the implementation (popularity init + swap
  refinement); the (1−1/e) guarantee is no longer attached to the teacher.
- "Exact decoupling" narrowed to conditional separability, with an explicit
  counterexample showing the joint problem does *not* separate.
- Proposition 3 replaced with a bound that completes the comparison to the
  interference-aware optimum and makes η explicit.
- The seven beam features replaced with the implemented ones.
- Exact PF coordinate update derived; the implemented rule relabelled a
  load-aware heuristic, with a worked counterexample.
- Explicit scheduling/power/SINR model added.
- Permutation invariance proved for the architecture (Proposition 5).
- "Worst-case cross-site AUC 0.528 → 0.948" corrected to 0.528 → 0.855.
- The "physically impossible" latency statement withdrawn; the 125× ratio
  marked unsupported.
- Ablation relabelled operation-bypass; active vs instantiated capacity
  distinguished.
- 463 KiB → 452.5 KiB.
- Table I rebuilt with "not reported" distinguished from "absent".
