#!/usr/bin/env python3
"""Copy the result artifacts the manuscript cites into ``results/``.

Run this once, from a machine (or Colab session) that has the project Drive
mounted. It copies only the files the paper actually transcribes numbers from,
reports anything missing, and refuses to copy artifacts from the superseded
pre-leakage-fix split.

    python scripts/fetch_results.py --drive /content/drive/MyDrive/Thesis
"""
import argparse
import shutil
import sys
from pathlib import Path

# artifact -> what it reproduces in the manuscript
WANTED = {
    # ---- DeepMIMO, Protocol A (receiver-ID disjoint) ----
    "spread64_clean_uid_v3/q1_data/clean_multiseed_test_group_metrics.csv":
        "per-group raw metrics; input to every paired test",
    "spread64_clean_uid_v3/q1_data/clean_multiseed_test_method_summary.csv":
        "per-method means",
    "spread64_clean_uid_v3/q1_data/clean_multiseed_test_paired_statistics.csv":
        "paired comparisons",
    "spread64_clean_uid_v3/q1_data/T13_clean_multiseed_final_test_table.tex":
        "Table V, naive and search-reference columns",
    "spread64_clean_uid_v3/q1_data/T21_clean_matched_learned_baseline_final_test.tex":
        "Table V, learned baselines",
    "spread64_clean_uid_v3/q1_data/T22_clean_matched_learned_baseline_paired_statistics.tex":
        "Table VI, paired statistics",
    "spread64_clean_uid_v3/q1_data/T24_clean_multiseed_component_ablation.tex":
        "Table VIII, operation-bypass ablation",
    "spread64_clean_uid_v3/q1_data/T25_clean_multiseed_component_ablation_statistics.tex":
        "Table VIII, significance",
    "spread64_clean_uid_v3/q1_data/T27_clean_runtime_communication_accounting.csv":
        "signalling column",
    "spread64_clean_uid_v3/q1_data/clean_runtime_forward_summary.csv":
        "SUPERSEDED latency (kept for provenance; see results/README.md)",
    "spread64_clean_uid_v3/q1_data/clean_validation_csi_noise_summary.csv":
        "CSI-noise robustness",
    "spread64_clean_uid_v3/q1_data/clean_validation_pf_iteration_summary.csv":
        "PF-refinement sensitivity",
    # ---- Protocol B (guard-banded coordinate-spatial) ----
    "spread64_spatial_v1/q1_data/T17_spatial_multiseed_final_test_table.tex":
        "spatial holdout results",
    "spread64_spatial_v1/q1_data/spatial_test_diversity_diagnostic.json":
        "spatial test-set diversity audit",
    # ---- order-symmetry audit and its control ----
    "spread64_clean_uid_v3/q1_data/clean_TEST_user_order_symmetry_summary.csv":
        "Table IX, native CNN order sensitivity (test split)",
    "spread64_clean_uid_v3/q1_data/clean_TEST_user_order_symmetry_paired_statistics.csv":
        "Table IX, paired statistics",
    "spread64_clean_uid_v3/q1_data/clean_TEST_order_augmented_symmetry_summary.csv":
        "Table X, order-augmented CNN control",
    # ---- theory verification ----
    "spread64_clean_uid_v3/q1_data/teacher_quality_reduced_instances.csv":
        "Table VII, solver quality vs exact optimum",
    "spread64_clean_uid_v3/q1_data/Cell220T_teacher_quality_and_epsilon.json":
        "eta and the epsilon distribution",
    "spread64_clean_uid_v3/q1_data/Cell220U_joint_epsilon_emin.json":
        "joint (eps_u, e_u) distribution for Proposition 4",
    "spread64_clean_uid_v3/q1_data/Cell220G3_submodularity_nested.json":
        "Sec. IV-D, nested-set submodularity test and the kappa sweep",
    "spread64_clean_uid_v3/q1_data/Cell220G3b_zero_gain_audit.json":
        "Sec. IV-D, zero-gain audit behind the floor discussion",
    "spread64_clean_uid_v3/q1_data/Cell220G4b_latency_paired.json":
        "Table VII, GPU latency with the identical-computation control",
    "spread64_clean_uid_v3/q1_data/Cell220G4c_latency_cpu.json":
        "Table VII, CPU latency under the same harness",
    # ---- DeepSense 6G ----
    "deepsense_corrected/deepsense_E5_corrected.csv":
        "Table XI, corrected cross-site protocol",
    "deepsense_corrected/deepsense_E5_protocol.json":
        "split and normalisation protocol record",
    "deepsense_corrected/deepsense_G5_onset.csv":
        "Table XIV, event-level blockage onset",
    "deepsense_corrected/deepsense_G5_protocol.json":
        "onset task definition and operating-point rule",
    "deepsense_multiscenario_E1.json":
        "in-domain results (UNCORRECTED split; see Sec. IX-B)",
    # ---- coupling across geometries and frequencies ----
    "geometry_sweep/epsilon_across_geometries.csv":
        "Table XIII, per-user eps across five scenarios",
    "geometry_sweep/epsilon_across_geometries.json":
        "Table XIII, summary quantiles and Prop. 4 coverage",
    # ---- second deployment, rebuilt end to end (Sec. VIII-F) ----
    "geometry_sweep/Cell220H0_second_geometry_audit.json":
        "Sec. VIII-F, audit of the archived second scenario",
    "geometry_sweep/Cell220H0b_pooling_validity.json":
        "Sec. VIII-F, duplicate-copy differences in ULP",
    "geometry_sweep/Cell220H0c_pooling_decision_test.json":
        "Sec. VIII-F, proof that the copy choice changes no decision",
    "o1_60_clean_uid_v1/manifest/H1_split_manifest.json":
        "Sec. VIII-F, the rebuilt leakage-free split and its audit",
    "o1_60_clean_uid_v1/norm_stats.json":
        "Sec. VIII-F, normalisation from the rebuilt train split only",
    "o1_60_clean_uid_v1/labels/H2_label_manifest.json":
        "Sec. VIII-F, regenerated expert labels",
    # CELL_H3b_diagnose.py writes into runs/ (the 40-epoch budget), which is
    # the run whose unfinished CNN motivated the longer budget; H3c writes
    # per-run files into runs_long/ but no diagnostics file of its own.
    "o1_60_clean_uid_v1/runs/H3b_diagnostics.json":
        "Sec. VIII-F, the MLP collapse and CNN convergence diagnostics",
    "o1_60_clean_uid_v1/results/H4_test_results.json":
        "Table XIV, held-out test and paired statistics",
    "o1_60_clean_uid_v1/results/H4_test_summary.csv":
        "Table XIV, per-method summary",
    # ---- review response ----
    "review_response/R1_greedy_Fm_baseline.json":
        "Sec. IV-E, greedy F_m at full scale on both deployments",
    "review_response/R2_epsilon_distributions.json":
        "Sec. VIII-G, full per-user epsilon distributions under power scaling",
    "review_response/R3_exact_pf_update.json":
        "Sec. V, exact positive-dJ association applied at evaluation time",
    "review_response/R4_attention_probe.json":
        "Sec. VII-C, co-selection lift and per-layer overlap interventions",
    "review_response/R5_popularity_message_val.json":
        "Sec. VIII-B, popularity-message variant, validation",
    "review_response/R5_popularity_message_test.json":
        "Sec. VIII-B, popularity-message variant, held-out test and paired stats",
    "review_response/R6_set_transformer_val.json":
        "Sec. VIII-E, set-invariant centralized baseline, validation",
    "review_response/R6_set_transformer_test.json":
        "Sec. VIII-E, set-invariant baseline, test and distinct-subset counts",
}


# Per-run training records for the second deployment.  Supplementary
# Section S-III-D compares best_val_eta across the two epoch budgets, so
# these are the artifacts behind that comparison.  They are OPTIONAL: which
# of them exist depends on how far each model ran under each budget, and a
# model that early-stopped or hit the cap does not necessarily leave a
# record for every seed.  Missing ones are reported, not treated as errors.
OPTIONAL = {
    "o1_60_clean_uid_v1/runs/Proposed_seed11_done.json":
        "Sec. VIII-F, Proposed seed 11 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/Proposed_seed22_done.json":
        "Sec. VIII-F, Proposed seed 22 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/Proposed_seed33_done.json":
        "Sec. VIII-F, Proposed seed 33 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/NoMsg_seed11_done.json":
        "Sec. VIII-F, NoMsg seed 11 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/NoMsg_seed22_done.json":
        "Sec. VIII-F, NoMsg seed 22 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/NoMsg_seed33_done.json":
        "Sec. VIII-F, NoMsg seed 33 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/MLP_seed11_done.json":
        "Sec. VIII-F, MLP seed 11 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/MLP_seed22_done.json":
        "Sec. VIII-F, MLP seed 22 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/MLP_seed33_done.json":
        "Sec. VIII-F, MLP seed 33 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/CNN_seed11_done.json":
        "Sec. VIII-F, CNN seed 11 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/CNN_seed22_done.json":
        "Sec. VIII-F, CNN seed 22 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs/CNN_seed33_done.json":
        "Sec. VIII-F, CNN seed 33 best_val_eta under the 40-epoch budget",
    "o1_60_clean_uid_v1/runs_long/Proposed_seed11_done.json":
        "Sec. VIII-F, Proposed seed 11 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/Proposed_seed22_done.json":
        "Sec. VIII-F, Proposed seed 22 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/Proposed_seed33_done.json":
        "Sec. VIII-F, Proposed seed 33 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/NoMsg_seed11_done.json":
        "Sec. VIII-F, NoMsg seed 11 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/NoMsg_seed22_done.json":
        "Sec. VIII-F, NoMsg seed 22 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/NoMsg_seed33_done.json":
        "Sec. VIII-F, NoMsg seed 33 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/MLP_seed11_done.json":
        "Sec. VIII-F, MLP seed 11 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/MLP_seed22_done.json":
        "Sec. VIII-F, MLP seed 22 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/MLP_seed33_done.json":
        "Sec. VIII-F, MLP seed 33 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/CNN_seed11_done.json":
        "Sec. VIII-F, CNN seed 11 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/CNN_seed22_done.json":
        "Sec. VIII-F, CNN seed 22 best_val_eta under the 150-epoch budget",
    "o1_60_clean_uid_v1/runs_long/CNN_seed33_done.json":
        "Sec. VIII-F, CNN seed 33 best_val_eta under the 150-epoch budget",
}

# never ship these: they came from the pre-fix split
FORBIDDEN_SUBSTRINGS = ("figs_final", "_SUPERSEDED", "legacy_evidence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True,
                    help="path to MyDrive/Thesis")
    ap.add_argument("--out", default=None, help="destination (default results/)")
    args = ap.parse_args()

    root = Path(args.drive)
    dest = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)

    copied, missing = [], []
    for rel, what in WANTED.items():
        if any(b in rel for b in FORBIDDEN_SUBSTRINGS):
            continue
        src = root / rel
        if src.exists():
            shutil.copy2(src, dest / src.name)
            copied.append((src.name, what))
        else:
            missing.append((rel, what))

    opt_copied, opt_missing = [], []
    for rel, what in OPTIONAL.items():
        src = root / rel
        if src.exists():
            shutil.copy2(src, dest / src.name)
            opt_copied.append(src.name)
        else:
            opt_missing.append(rel)

    print(f"copied {len(copied)} artifact(s) into {dest}")
    for n, w in copied:
        print(f"  + {n:62} {w}")
    if opt_copied:
        print(f"\nplus {len(opt_copied)} optional per-run record(s)")
    if opt_missing:
        print(f"{len(opt_missing)} optional record(s) not present "
              f"(expected for runs that did not complete; not an error)")

    if missing:
        print(f"\n{len(missing)} MISSING — the cell that produces each has not been run:")
        for n, w in missing:
            print(f"  - {n}")
            print(f"      ({w})")
        print("\nThe release is still usable; the manuscript simply cannot be")
        print("re-derived end to end until these are present.")
        return 1
    print("\nall cited artifacts present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
