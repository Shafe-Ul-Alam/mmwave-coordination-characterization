# ============================================================
# Cell 220S — ORDER-AUGMENTED CNN CONTROL
#
# Generated from Cell 220J by mechanical substitution, so the data,
# targets, objective, optimiser, schedule, seeds, batch sizes and
# validation-selection logic are byte-identical to the baseline the
# paper already reports. Exactly three things differ:
#
#   1. MODEL_NAMES is restricted to MatchedCNN2D. The pooled MLP is
#      analytically permutation-invariant (Cell 220L measured exactly
#      1.0 on every metric), so augmenting it would change nothing.
#   2. ORDER_AUGMENT applies a fresh user permutation to each training
#      batch, permuting the input and the per-user association target
#      together. Beam targets are per-BS and are left untouched.
#   3. RUN_ROOT points at a new directory, AND every q1_data artifact is
#      renamed with a `clean_cnn_order_augmented_` prefix, so neither the
#      checkpoints nor the summary files from Cell 220J are overwritten.
#      (An earlier version of this cell separated only RUN_ROOT and did
#      clobber 220J's validation summary; that is fixed here.)
#
# WHY THIS MATTERS
#   Cell 220L/220R show the CNN's decisions depend on user ordering.
#   That is consistent with three different explanations:
#     (a) the architecture cannot represent the symmetry at all;
#     (b) it could, but this training serialisation taught it to lean
#         on the dataset's receiver-ID order;
#     (c) the dependence is cheap to remove and costs no accuracy.
#   Without this control a reviewer can fairly object that we penalised
#   the CNN for a training choice rather than an architectural limit.
#
# AFTER THIS CELL
#   Run Cell 220K's test protocol pointed at RUN_ROOT to get the
#   augmented CNN's clean test efficiency, and Cell 220R with
#   MatchedCNN2D pointed at RUN_ROOT to get its order sensitivity.
#   Report three rows: CNN (native), CNN (order-augmented), Proposed.
# ============================================================

# ============================================================
# Cell 220S — MATCHED CLEAN MULTI-SEED MLP + CNN BASELINE TRAINING
#
# Purpose
#   1) Train two matched learned baselines on the exact clean protocol:
#        - MatchedPooledMLP
#        - MatchedCNN2D
#   2) Use the same 2,000 train groups, 200 validation groups,
#      expert targets, normalization, objective, seeds, optimizer family,
#      PF refinement, and validation-only checkpoint selection as v14.
#   3) Save reconnect-safe latest/best checkpoints after every epoch.
#   4) Keep the clean held-out test completely unloaded.
#
# Fairness controls
#   - Same five seeds: [11, 22, 33, 44, 55].
#   - Same objective: beam BCE + 0.5 association CE.
#   - Same validation search references and final 10-step PF refinement.
#   - Parameter counts are close to JointDecGATv14 (221,125):
#       MatchedPooledMLP: 219,859
#       MatchedCNN2D   : 222,166
#   - Test groups are never loaded or evaluated here.
#
# Reconnect behavior
#   - Completed model/seed runs are skipped.
#   - Interrupted runs resume from latest.pt.
#   - Rerun this identical cell after a reconnect.
# ============================================================

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Google Drive
# ------------------------------------------------------------
try:
    from google.colab import drive

    try:
        drive.mount(
            "/content/drive",
            force_remount=False,
        )
    except Exception:
        drive.mount(
            "/content/drive",
            force_remount=True,
        )

    if not Path(
        "/content/drive/MyDrive"
    ).exists():
        drive.mount(
            "/content/drive",
            force_remount=True,
        )

except Exception as drive_error:
    raise RuntimeError(
        "Google Drive mount failed. Reconnect and rerun this "
        f"same cell. Original error: {drive_error}"
    )


# ------------------------------------------------------------
# Fixed paths
# ------------------------------------------------------------
CLEAN_ROOT = Path(
    "/content/drive/MyDrive/Thesis/spread64_clean_uid_v3"
)

TRAIN_DIR = CLEAN_ROOT / "train"
VAL_DIR = CLEAN_ROOT / "val"
DATA_DIR = CLEAN_ROOT / "q1_data"

TARGET_NPZ = (
    DATA_DIR
    / "clean_train_expert_targets_v1.npz"
)

TRAINING_PLAN_JSON = (
    DATA_DIR
    / "clean_multiseed_training_plan_v1.json"
)

VAL_REFERENCE_ROOT = (
    CLEAN_ROOT
    / "search_reference_v1"
    / "val"
)

RUN_ROOT = (
    CLEAN_ROOT
    / "clean_cnn_order_augmented_v1"
)

RUN_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Fixed scientific configuration
# ------------------------------------------------------------
SEEDS = [
    11,
    22,
    33,
    44,
    55,
]

MODEL_NAMES = [
    "MatchedCNN2D",
]

# Cell 220S controls
ORDER_AUGMENT = True
AUG_SEED_BASE = 20261106   # augmentation stream is re-derived per run seed

MAX_EPOCHS = 40
MIN_EPOCHS = 12
VALIDATE_EVERY = 2
EARLY_STOPPING_PATIENCE_EVALS = 7

GPU_BATCH_SIZE = {
    "MatchedPooledMLP":
        32,
    "MatchedCNN2D":
        16,
}

CPU_BATCH_SIZE = {
    "MatchedPooledMLP":
        8,
    "MatchedCNN2D":
        2,
}

GPU_VALIDATION_BATCH_SIZE = {
    "MatchedPooledMLP":
        32,
    "MatchedCNN2D":
        16,
}

CPU_VALIDATION_BATCH_SIZE = {
    "MatchedPooledMLP":
        16,
    "MatchedCNN2D":
        4,
}

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 1.0

BEAM_LOSS_WEIGHT = 1.0
ASSOCIATION_LOSS_WEIGHT = 0.5

NOISE_VAR = 1e-9
NB = 64
M = 3
B_RF = 8
EXPECTED_U = 181

FINAL_PF_ITERATIONS = 10

CPU_THREAD_CAP = 8

VALIDATION_SUMMARY_CSV = (
    DATA_DIR
    / "clean_cnn_order_augmented_validation_summary.csv"
)

VALIDATION_AGGREGATE_JSON = (
    DATA_DIR
    / "clean_cnn_order_augmented_validation_aggregate.json"
)

LOSS_FIGURE_PNG = (
    DATA_DIR
    / "clean_cnn_order_augmented_training_loss.png"
)

LOSS_FIGURE_PDF = (
    DATA_DIR
    / "clean_cnn_order_augmented_training_loss.pdf"
)

VALIDATION_FIGURE_PNG = (
    DATA_DIR
    / "clean_cnn_order_augmented_validation_efficiency.png"
)

VALIDATION_FIGURE_PDF = (
    DATA_DIR
    / "clean_cnn_order_augmented_validation_efficiency.pdf"
)

MASTER_PROGRESS_JSON = (
    DATA_DIR
    / "Cell220S_order_augmented_progress.json"
)


# ------------------------------------------------------------
# Source checks
# ------------------------------------------------------------
for required_path in [
    TARGET_NPZ,
    TRAINING_PLAN_JSON,
]:
    assert required_path.exists(), (
        f"Missing required clean source: {required_path}"
    )

train_files = sorted(
    TRAIN_DIR.glob(
        "g_*.npy"
    )
)

validation_files = sorted(
    VAL_DIR.glob(
        "g_*.npy"
    )
)

assert len(
    train_files
) == 2000

assert len(
    validation_files
) == 200

clean_norm_path = (
    CLEAN_ROOT
    / "norm_stats.json"
)

assert clean_norm_path.exists()

with open(
    clean_norm_path,
    "r",
    encoding="utf-8",
) as handle:
    clean_norm = json.load(
        handle
    )

MU_CLEAN = float(
    clean_norm[
        "mu"
    ]
)

SD_CLEAN = float(
    clean_norm[
        "sd"
    ]
)


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------
USE_CUDA = bool(
    torch.cuda.is_available()
)

DEVICE = torch.device(
    "cuda"
    if USE_CUDA
    else "cpu"
)

if not USE_CUDA:
    cpu_threads = max(
        1,
        min(
            CPU_THREAD_CAP,
            os.cpu_count()
            or 1,
        ),
    )

    try:
        torch.set_num_threads(
            cpu_threads
        )
    except Exception:
        pass

    try:
        torch.set_num_interop_threads(
            max(
                1,
                min(
                    2,
                    cpu_threads,
                ),
            )
        )
    except Exception:
        pass

else:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

try:
    torch.set_float32_matmul_precision(
        "high"
    )
except Exception:
    pass


# ------------------------------------------------------------
# Shared helpers from the validated clean-v14 pipeline
# ------------------------------------------------------------


def autocast_context():
    if USE_CUDA:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )

    return nullcontext()


def make_grad_scaler():
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=USE_CUDA,
        )
    except Exception:
        return torch.cuda.amp.GradScaler(
            enabled=USE_CUDA,
        )


def move_optimizer_state_to_device(
    optimizer,
    device,
):
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(
    path,
    block_size=1024 * 1024,
):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def atomic_json_write(
    path,
    payload,
):
    temporary = Path(
        str(path) + ".temporary"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        temporary,
        path,
    )


def atomic_torch_save(
    path,
    payload,
):
    temporary = Path(
        str(path) + ".temporary"
    )

    torch.save(
        payload,
        temporary,
    )

    os.replace(
        temporary,
        path,
    )


def safe_torch_load(
    path,
    map_location,
):
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )


def spectral_efficiency(
    gain,
):
    gain = np.asarray(
        gain,
        dtype=np.float64,
    )

    return np.log2(
        1.0
        + np.maximum(gain, 0.0)
        / NOISE_VAR
    )


def normalized_clean_input(
    gain,
):
    return (
        (
            np.log10(
                np.maximum(
                    gain,
                    1e-20,
                )
            )
            - MU_CLEAN
        )
        / SD_CLEAN
    ).astype(np.float32)


def effective_spectral_efficiency(
    spectral_efficiency_array,
    active_beams,
):
    users = (
        spectral_efficiency_array.shape[0]
    )

    output = np.zeros(
        (
            users,
            M,
        ),
        dtype=np.float64,
    )

    for base_station in range(M):
        selected = sorted(
            int(beam)
            for beam
            in active_beams[base_station]
        )

        output[
            :,
            base_station,
        ] = spectral_efficiency_array[
            :,
            base_station,
            selected,
        ].max(axis=1)

    return output


def pf_assoc_with_info(
    effective_rates,
    iterations=FINAL_PF_ITERATIONS,
    initial_association=None,
):
    users, base_stations = (
        effective_rates.shape
    )

    log_effective_rates = np.log(
        np.maximum(
            effective_rates,
            1e-300,
        )
    )

    if initial_association is None:
        association = (
            effective_rates
            .argmax(axis=1)
            .astype(np.int64)
        )
    else:
        association = np.asarray(
            initial_association,
            dtype=np.int64,
        ).copy()

    load = np.bincount(
        association,
        minlength=base_stations,
    ).astype(np.float64)

    converged = False
    iterations_used = 0

    for iteration in range(iterations):
        changed = False

        for user in range(users):
            current = int(
                association[user]
            )

            candidate_utility = (
                log_effective_rates[user]
                - np.log(load + 1.0)
            )

            candidate_utility[current] = (
                log_effective_rates[
                    user,
                    current,
                ]
                - np.log(
                    max(
                        load[current],
                        1.0,
                    )
                )
            )

            best_base_station = int(
                np.argmax(
                    candidate_utility
                )
            )

            if best_base_station != current:
                load[current] -= 1.0
                load[best_base_station] += 1.0
                association[user] = (
                    best_base_station
                )
                changed = True

        iterations_used = iteration + 1

        if not changed:
            converged = True
            break

    return (
        association,
        iterations_used,
        converged,
    )


def rates_from_assignment(
    effective_rates,
    association,
):
    users = effective_rates.shape[0]

    load = np.bincount(
        association,
        minlength=M,
    ).astype(np.float64)

    safe_load = np.maximum(
        load,
        1.0,
    )

    rates = (
        effective_rates[
            np.arange(users),
            association,
        ]
        / safe_load[association]
    )

    return (
        np.maximum(
            rates,
            1e-12,
        ),
        load,
    )


def jain_index(
    rates,
):
    rates = np.asarray(
        rates,
        dtype=np.float64,
    )

    denominator = (
        len(rates)
        * np.sum(
            rates ** 2
        )
    )

    if denominator <= 0:
        return 0.0

    return float(
        (
            np.sum(rates) ** 2
        )
        / denominator
    )


def subset_redundancy_from_gain(
    gain,
    active_beams,
):
    log_gain = np.log10(
        np.maximum(
            gain,
            1e-20,
        )
    )

    relative_log = (
        log_gain
        - log_gain.max(
            axis=2,
            keepdims=True,
        )
    )

    coverage = 10.0 ** relative_log

    values = []

    for base_station in range(M):
        profiles = coverage[
            :,
            base_station,
            :,
        ]

        norms = np.linalg.norm(
            profiles,
            axis=0,
            keepdims=True,
        )

        normalized = (
            profiles
            / np.maximum(
                norms,
                1e-12,
            )
        )

        overlap = (
            normalized.T
            @ normalized
        )

        beams = np.asarray(
            sorted(
                active_beams[
                    base_station
                ]
            ),
            dtype=int,
        )

        subset = overlap[
            np.ix_(
                beams,
                beams,
            )
        ]

        mask = ~np.eye(
            len(beams),
            dtype=bool,
        )

        values.append(
            float(
                subset[mask].mean()
            )
        )

    return float(
        np.mean(values)
    )


# ------------------------------------------------------------
# Matched learned baseline architectures
# ------------------------------------------------------------
class MatchedPooledMLP(nn.Module):
    """
    Shared per-user MLP + permutation-invariant mean/max pooling.

    No graph edges, message passing, beam-overlap matrix, or attention.
    """

    def __init__(
        self,
        users=EXPECTED_U,
        base_stations=M,
        beams=NB,
        user_dimension=112,
        hidden_dimension=256,
    ):
        super().__init__()

        self.users = users
        self.base_stations = base_stations
        self.beams = beams
        self.user_dimension = user_dimension

        input_dimension = (
            base_stations
            * beams
        )

        self.user_encoder = nn.Sequential(
            nn.Linear(
                input_dimension,
                hidden_dimension,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_dimension,
                user_dimension,
            ),
            nn.ReLU(),
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(
                2
                * user_dimension,
                user_dimension,
            ),
            nn.ReLU(),
            nn.Linear(
                user_dimension,
                user_dimension,
            ),
            nn.ReLU(),
        )

        self.association_head = nn.Sequential(
            nn.Linear(
                2
                * user_dimension,
                user_dimension,
            ),
            nn.ReLU(),
            nn.Linear(
                user_dimension,
                base_stations,
            ),
        )

        self.beam_head = nn.Sequential(
            nn.Linear(
                user_dimension,
                hidden_dimension,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_dimension,
                base_stations
                * beams,
            ),
        )

    def forward(
        self,
        normalized_input,
    ):
        batch, users, base_stations, beams = (
            normalized_input.shape
        )

        user_hidden = self.user_encoder(
            normalized_input.reshape(
                batch,
                users,
                base_stations
                * beams,
            )
        )

        global_context = (
            self.context_encoder(
                torch.cat(
                    [
                        user_hidden.mean(
                            dim=1
                        ),
                        user_hidden.amax(
                            dim=1
                        ),
                    ],
                    dim=-1,
                )
            )
        )

        expanded_context = (
            global_context
            .unsqueeze(1)
            .expand(
                batch,
                users,
                self.user_dimension,
            )
        )

        association_logits = (
            self.association_head(
                torch.cat(
                    [
                        user_hidden,
                        expanded_context,
                    ],
                    dim=-1,
                )
            )
        )

        beam_logits = (
            self.beam_head(
                global_context
            ).reshape(
                batch,
                base_stations,
                beams,
            )
        )

        return (
            beam_logits,
            association_logits,
        )


class MatchedCNN2D(nn.Module):
    """
    Fully convolutional baseline over the user-by-beam tensor.

    It has no explicit graph construction, decentralized message passing,
    overlap-conditioned attention, or learned inter-BS message exchange.
    """

    def __init__(
        self,
        base_stations=M,
        channels=(
            64,
            80,
            104,
            104,
        ),
    ):
        super().__init__()

        c1, c2, c3, c4 = channels

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(
                base_stations,
                c1,
                kernel_size=(
                    3,
                    5,
                ),
                padding=(
                    1,
                    2,
                ),
            ),
            nn.ReLU(),
            nn.Conv2d(
                c1,
                c2,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                c2,
                c3,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                c3,
                c4,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
        )

        self.association_head = nn.Conv1d(
            c4,
            base_stations,
            kernel_size=1,
        )

        self.beam_head = nn.Conv1d(
            c4,
            base_stations,
            kernel_size=1,
        )

    def forward(
        self,
        normalized_input,
    ):
        # B x M x U x NB
        feature_map = self.feature_extractor(
            normalized_input.permute(
                0,
                2,
                1,
                3,
            )
        )

        # Average over beams, then classify each user.
        association_logits = (
            self.association_head(
                feature_map.mean(
                    dim=-1
                )
            )
            .permute(
                0,
                2,
                1,
            )
        )

        # Average over users, then score each beam at each BS.
        beam_logits = self.beam_head(
            feature_map.mean(
                dim=2
            )
        )

        return (
            beam_logits,
            association_logits,
        )


def build_model(
    model_name,
):
    if model_name == "MatchedPooledMLP":
        return MatchedPooledMLP()

    if model_name == "MatchedCNN2D":
        return MatchedCNN2D()

    raise KeyError(
        model_name
    )


MODEL_PARAMETER_COUNTS = {
    model_name:
        sum(
            parameter.numel()
            for parameter
            in build_model(
                model_name
            ).parameters()
        )
    for model_name
    in MODEL_NAMES
}

# (MatchedPooledMLP assertion removed: Cell 220S trains the CNN only)

assert MODEL_PARAMETER_COUNTS[
    "MatchedCNN2D"
] == 222_166, MODEL_PARAMETER_COUNTS


print("=" * 108)
print("CELL 220S — MATCHED CLEAN MULTI-SEED MLP + CNN BASELINE TRAINING")
print("=" * 108)

print(f"Device                         : {DEVICE}")

if USE_CUDA:
    print(
        f"GPU                            : "
        f"{torch.cuda.get_device_name(0)}"
    )
else:
    print("GPU                            : unavailable")
    print(
        f"CPU threads                    : "
        f"{torch.get_num_threads()}"
    )

print(f"Train groups                   : {len(train_files)}")
print(f"Validation groups              : {len(validation_files)}")
print("Test groups loaded             : NO")
print(f"Models                         : {MODEL_NAMES}")
print(f"Seeds/model                    : {SEEDS}")
print(f"Maximum epochs                 : {MAX_EPOCHS}")
print(f"Learning rate                  : {LEARNING_RATE}")
print("Objective                      : beam BCE + 0.5 association CE")
print("Checkpoint selection           : validation GM rate only")
print(
    f"Clean normalization mu, sd     : "
    f"{MU_CLEAN:.6f}, {SD_CLEAN:.6f}"
)
print(
    f"MatchedCNN2D parameters        : "
    f"{MODEL_PARAMETER_COUNTS['MatchedCNN2D']:,}"
)
print("JointDecGATv14 reference params: 221,125")
print("Reconnect safety               : latest.pt saved after every epoch")
print("Test used for selection        : NO")


# ------------------------------------------------------------
# Load and align targets
# ------------------------------------------------------------
print(
    "\n[1/6] Loading and verifying clean expert targets..."
)

with np.load(
    TARGET_NPZ,
    allow_pickle=False,
) as target_payload:
    target_group_files = (
        target_payload[
            "group_files"
        ].astype(str)
    )

    beam_targets_np = (
        target_payload[
            "beam_targets"
        ].astype(
            np.float32
        )
    )

    association_targets_np = (
        target_payload[
            "association"
        ].astype(
            np.int64
        )
    )


assert target_group_files.shape == (
    len(
        train_files
    ),
)

assert beam_targets_np.shape == (
    len(
        train_files
    ),
    M,
    NB,
)

assert association_targets_np.shape == (
    len(
        train_files
    ),
    EXPECTED_U,
)

expected_group_names = np.asarray([
    path.name
    for path
    in train_files
])

assert np.array_equal(
    target_group_files,
    expected_group_names,
)

assert np.all(
    beam_targets_np.sum(
        axis=2
    )
    == B_RF
)

assert np.all(
    (
        association_targets_np
        >= 0
    )
    & (
        association_targets_np
        < M
    )
)

print("Target alignment verified ✅")


# ------------------------------------------------------------
# Load clean train and validation data once
# ------------------------------------------------------------
print(
    "\n[2/6] Loading and normalizing clean train/validation groups..."
)

load_start = time.time()

train_input_np = np.empty(
    (
        len(
            train_files
        ),
        EXPECTED_U,
        M,
        NB,
    ),
    dtype=np.float32,
)

for group_index, group_path in enumerate(
    train_files
):
    gain = np.asarray(
        np.load(
            group_path,
            allow_pickle=False,
        ),
        dtype=np.float64,
    )

    assert gain.shape == (
        EXPECTED_U,
        M,
        NB,
    )

    train_input_np[
        group_index
    ] = normalized_clean_input(
        gain
    )

    if (
        group_index + 1
    ) % 250 == 0:
        print(
            f"  loaded train "
            f"{group_index + 1}/"
            f"{len(train_files)}"
        )


validation_input_np = np.empty(
    (
        len(
            validation_files
        ),
        EXPECTED_U,
        M,
        NB,
    ),
    dtype=np.float32,
)

validation_gain_np = np.empty_like(
    validation_input_np,
    dtype=np.float32,
)

validation_spectral_efficiency_np = np.empty_like(
    validation_input_np,
    dtype=np.float32,
)

validation_reference_gm = np.empty(
    len(
        validation_files
    ),
    dtype=np.float64,
)

for group_index, group_path in enumerate(
    validation_files
):
    gain = np.asarray(
        np.load(
            group_path,
            allow_pickle=False,
        ),
        dtype=np.float64,
    )

    assert gain.shape == (
        EXPECTED_U,
        M,
        NB,
    )

    validation_gain_np[
        group_index
    ] = gain.astype(
        np.float32
    )

    validation_input_np[
        group_index
    ] = normalized_clean_input(
        gain
    )

    validation_spectral_efficiency_np[
        group_index
    ] = spectral_efficiency(
        gain
    ).astype(
        np.float32
    )

    reference_path = (
        VAL_REFERENCE_ROOT
        / f"reference_{group_index:04d}.npz"
    )

    assert reference_path.exists(), (
        reference_path
    )

    with np.load(
        reference_path,
        allow_pickle=False,
    ) as reference_payload:
        validation_reference_gm[
            group_index
        ] = float(
            reference_payload[
                "gm_rate"
            ]
        )


assert np.all(
    validation_reference_gm > 0
)

print(
    f"Data loaded in "
    f"{time.time() - load_start:.1f} seconds ✅"
)


# ------------------------------------------------------------
# CPU tensors
# ------------------------------------------------------------
train_input_cpu = torch.from_numpy(
    train_input_np
)

beam_targets_cpu = torch.from_numpy(
    beam_targets_np
)

association_targets_cpu = torch.from_numpy(
    association_targets_np
)

validation_input_cpu = torch.from_numpy(
    validation_input_np
)


# ------------------------------------------------------------
# Shared validation
# ------------------------------------------------------------
@torch.no_grad()
def evaluate_validation(
    model,
    batch_size,
):
    model.eval()

    subset_blocks = []
    initial_association_blocks = []

    for start in range(
        0,
        len(
            validation_files
        ),
        batch_size,
    ):
        end = min(
            start
            + batch_size,
            len(
                validation_files
            ),
        )

        batch_input = (
            validation_input_cpu[
                start:end
            ]
            .to(
                DEVICE,
                non_blocking=USE_CUDA,
            )
        )

        with autocast_context():
            (
                beam_logits,
                association_logits,
            ) = model(
                batch_input
            )

        assert beam_logits.shape == (
            end - start,
            M,
            NB,
        )

        assert association_logits.shape == (
            end - start,
            EXPECTED_U,
            M,
        )

        subset_blocks.append(
            torch.topk(
                beam_logits,
                B_RF,
                dim=-1,
            ).indices.cpu().numpy()
        )

        initial_association_blocks.append(
            association_logits.argmax(
                dim=-1
            ).cpu().numpy()
        )


    predicted_subsets = np.concatenate(
        subset_blocks,
        axis=0,
    )

    predicted_initial_association = np.concatenate(
        initial_association_blocks,
        axis=0,
    )

    rows = []

    for group_index in range(
        len(
            validation_files
        )
    ):
        active_beams = [
            set(
                predicted_subsets[
                    group_index,
                    base_station,
                ].tolist()
            )
            for base_station
            in range(M)
        ]

        assert all(
            len(
                active_beams[
                    base_station
                ]
            )
            == B_RF
            for base_station
            in range(M)
        )

        effective_rates = (
            effective_spectral_efficiency(
                validation_spectral_efficiency_np[
                    group_index
                ],
                active_beams,
            )
        )

        (
            association,
            pf_iterations,
            pf_converged,
        ) = pf_assoc_with_info(
            effective_rates,
            iterations=FINAL_PF_ITERATIONS,
            initial_association=(
                predicted_initial_association[
                    group_index
                ]
            ),
        )

        rates, load = rates_from_assignment(
            effective_rates,
            association,
        )

        gm_rate = float(
            np.exp(
                np.mean(
                    np.log(
                        rates
                    )
                )
            )
        )

        rows.append({
            "group_index":
                group_index,
            "group_file":
                validation_files[
                    group_index
                ].name,
            "gm_rate":
                gm_rate,
            "pf_efficiency_vs_search":
                float(
                    gm_rate
                    / max(
                        validation_reference_gm[
                            group_index
                        ],
                        1e-30,
                    )
                ),
            "p5_rate":
                float(
                    np.percentile(
                        rates,
                        5,
                    )
                ),
            "jain":
                jain_index(
                    rates
                ),
            "selected_set_redundancy":
                subset_redundancy_from_gain(
                    validation_gain_np[
                        group_index
                    ],
                    active_beams,
                ),
            "load_std":
                float(
                    np.std(
                        load
                    )
                ),
            "pf_iterations":
                int(
                    pf_iterations
                ),
            "pf_converged":
                int(
                    bool(
                        pf_converged
                    )
                ),
            "beam_budget_violation":
                0,
            "association_violation":
                int(
                    association.shape
                    != (
                        EXPECTED_U,
                    )
                    or np.any(
                        association
                        < 0
                    )
                    or np.any(
                        association
                        >= M
                    )
                ),
            "selected_beams":
                "|".join(
                    ",".join(
                        str(
                            beam
                        )
                        for beam
                        in sorted(
                            active_beams[
                                base_station
                            ]
                        )
                    )
                    for base_station
                    in range(M)
                ),
        })


    validation_frame = pd.DataFrame(
        rows
    )

    summary = {
        "mean_gm_rate":
            float(
                validation_frame[
                    "gm_rate"
                ].mean()
            ),
        "mean_pf_efficiency_vs_search":
            float(
                validation_frame[
                    "pf_efficiency_vs_search"
                ].mean()
            ),
        "mean_p5_rate":
            float(
                validation_frame[
                    "p5_rate"
                ].mean()
            ),
        "mean_jain":
            float(
                validation_frame[
                    "jain"
                ].mean()
            ),
        "mean_selected_set_redundancy":
            float(
                validation_frame[
                    "selected_set_redundancy"
                ].mean()
            ),
        "mean_load_std":
            float(
                validation_frame[
                    "load_std"
                ].mean()
            ),
        "mean_pf_iterations":
            float(
                validation_frame[
                    "pf_iterations"
                ].mean()
            ),
        "pf_convergence_rate":
            float(
                validation_frame[
                    "pf_converged"
                ].mean()
            ),
        "beam_budget_violation_rate":
            float(
                validation_frame[
                    "beam_budget_violation"
                ].mean()
            ),
        "association_violation_rate":
            float(
                validation_frame[
                    "association_violation"
                ].mean()
            ),
    }

    return (
        summary,
        validation_frame,
    )


# ------------------------------------------------------------
# Train one baseline/model/seed
# ------------------------------------------------------------
def train_one_run(
    model_name,
    seed,
):
    model_root = (
        RUN_ROOT
        / model_name
    )

    seed_directory = (
        model_root
        / f"seed_{seed}"
    )

    seed_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest_checkpoint_path = (
        seed_directory
        / "latest.pt"
    )

    best_checkpoint_path = (
        seed_directory
        / "best.pt"
    )

    history_csv_path = (
        seed_directory
        / "history.csv"
    )

    best_validation_csv_path = (
        seed_directory
        / "best_validation_group_metrics.csv"
    )

    complete_json_path = (
        seed_directory
        / "complete.json"
    )

    if (
        complete_json_path.exists()
        and best_checkpoint_path.exists()
    ):
        with open(
            complete_json_path,
            "r",
            encoding="utf-8",
        ) as handle:
            complete_payload = json.load(
                handle
            )

        if bool(
            complete_payload.get(
                "complete",
                False,
            )
        ):
            assert complete_payload[
                "model_name"
            ] == model_name

            print(
                f"\n{model_name} seed {seed}: "
                "already complete — skipped ✅"
            )

            return complete_payload


    set_seed(
        seed
    )

    # Cell 220S: seed the augmentation stream FROM THE RUN SEED, so that
    # resuming after a disconnect reproduces the same permutation sequence
    # for the remaining seeds (220J is resumable and skips completed runs).
    AUG_RNG = np.random.default_rng(
        AUG_SEED_BASE
        + seed
    )

    model = build_model(
        model_name
    ).to(
        DEVICE
    )

    parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    assert parameter_count == MODEL_PARAMETER_COUNTS[
        model_name
    ]

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        )
    )

    scaler = make_grad_scaler()

    beam_criterion = nn.BCEWithLogitsLoss()
    association_criterion = nn.CrossEntropyLoss()

    batch_size = (
        GPU_BATCH_SIZE[
            model_name
        ]
        if USE_CUDA
        else CPU_BATCH_SIZE[
            model_name
        ]
    )

    validation_batch_size = (
        GPU_VALIDATION_BATCH_SIZE[
            model_name
        ]
        if USE_CUDA
        else CPU_VALIDATION_BATCH_SIZE[
            model_name
        ]
    )

    start_epoch = 1
    best_validation_gm = -np.inf
    best_epoch = 0
    evaluations_without_improvement = 0
    history = []


    if latest_checkpoint_path.exists():
        checkpoint = safe_torch_load(
            latest_checkpoint_path,
            map_location=DEVICE,
        )

        assert checkpoint[
            "model_name"
        ] == model_name

        assert int(
            checkpoint[
                "parameter_count"
            ]
        ) == parameter_count

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state_dict"
            ]
        )

        move_optimizer_state_to_device(
            optimizer,
            DEVICE,
        )

        scheduler.load_state_dict(
            checkpoint[
                "scheduler_state_dict"
            ]
        )

        if (
            USE_CUDA
            and checkpoint.get(
                "scaler_state_dict"
            )
        ):
            scaler.load_state_dict(
                checkpoint[
                    "scaler_state_dict"
                ]
            )

        start_epoch = int(
            checkpoint[
                "epoch"
            ]
        ) + 1

        best_validation_gm = float(
            checkpoint[
                "best_validation_gm"
            ]
        )

        best_epoch = int(
            checkpoint[
                "best_epoch"
            ]
        )

        evaluations_without_improvement = int(
            checkpoint[
                "evaluations_without_improvement"
            ]
        )

        history = list(
            checkpoint.get(
                "history",
                [],
            )
        )

        print(
            f"\n{model_name} seed {seed}: resumed "
            f"from epoch {start_epoch - 1} ✅"
        )

    else:
        print(
            f"\n{model_name} seed {seed}: starting fresh"
        )


    print(
        f"{model_name} seed {seed}: "
        f"batch {batch_size}, validation batch "
        f"{validation_batch_size}, parameters "
        f"{parameter_count:,}"
    )

    run_start = time.time()
    stopped_early = False
    last_epoch_completed = (
        start_epoch - 1
    )

    for epoch in range(
        start_epoch,
        MAX_EPOCHS + 1,
    ):
        last_epoch_completed = epoch
        model.train()

        epoch_generator = torch.Generator()
        epoch_generator.manual_seed(
            seed
            * 100000
            + epoch
        )

        permutation = torch.randperm(
            len(
                train_files
            ),
            generator=epoch_generator,
        )

        running_total_loss = 0.0
        running_beam_loss = 0.0
        running_association_loss = 0.0
        processed = 0

        epoch_start = time.time()

        for start in range(
            0,
            len(
                train_files
            ),
            batch_size,
        ):
            indices = permutation[
                start:
                start
                + batch_size
            ]

            batch_input = (
                train_input_cpu[
                    indices
                ]
                .to(
                    DEVICE,
                    non_blocking=USE_CUDA,
                )
            )

            batch_beam_target = (
                beam_targets_cpu[
                    indices
                ]
                .to(
                    DEVICE,
                    non_blocking=USE_CUDA,
                )
            )

            batch_association_target = (
                association_targets_cpu[
                    indices
                ]
                .to(
                    DEVICE,
                    non_blocking=USE_CUDA,
                )
            )


            # ---------- Cell 220S: user-order augmentation ----------
            # Permute the user axis of the input and of the per-user
            # association target together. Beam targets are per-BS and
            # carry no user index, so they are left untouched.
            # One fresh permutation per batch, drawn from a stream seeded
            # by the run seed so the experiment is reproducible.
            if ORDER_AUGMENT:
                user_perm = torch.from_numpy(
                    AUG_RNG.permutation(EXPECTED_U)
                ).to(DEVICE)

                batch_input = batch_input[
                    :,
                    user_perm,
                ]

                batch_association_target = batch_association_target[
                    :,
                    user_perm,
                ]
            # --------------------------------------------------------

            optimizer.zero_grad(
                set_to_none=True
            )

            with autocast_context():
                (
                    beam_logits,
                    association_logits,
                ) = model(
                    batch_input
                )

                assert beam_logits.shape == (
                    len(
                        indices
                    ),
                    M,
                    NB,
                )

                assert association_logits.shape == (
                    len(
                        indices
                    ),
                    EXPECTED_U,
                    M,
                )

                beam_loss = beam_criterion(
                    beam_logits,
                    batch_beam_target,
                )

                association_loss = association_criterion(
                    association_logits.reshape(
                        -1,
                        M,
                    ),
                    batch_association_target.reshape(
                        -1
                    ),
                )

                total_loss = (
                    BEAM_LOSS_WEIGHT
                    * beam_loss
                    + ASSOCIATION_LOSS_WEIGHT
                    * association_loss
                )


            scaler.scale(
                total_loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP_NORM,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            batch_count = int(
                batch_input.shape[
                    0
                ]
            )

            processed += batch_count

            running_total_loss += float(
                total_loss.detach().item()
            ) * batch_count

            running_beam_loss += float(
                beam_loss.detach().item()
            ) * batch_count

            running_association_loss += float(
                association_loss.detach().item()
            ) * batch_count


        mean_total_loss = (
            running_total_loss
            / processed
        )

        mean_beam_loss = (
            running_beam_loss
            / processed
        )

        mean_association_loss = (
            running_association_loss
            / processed
        )

        epoch_record = {
            "model_name":
                model_name,
            "seed":
                seed,
            "epoch":
                epoch,
            "train_total_loss":
                mean_total_loss,
            "train_beam_loss":
                mean_beam_loss,
            "train_association_loss":
                mean_association_loss,
            "learning_rate":
                float(
                    optimizer.param_groups[
                        0
                    ][
                        "lr"
                    ]
                ),
            "epoch_seconds":
                float(
                    time.time()
                    - epoch_start
                ),
            "validation_evaluated":
                0,
            "validation_mean_gm_rate":
                np.nan,
            "validation_mean_efficiency":
                np.nan,
            "validation_mean_p5_rate":
                np.nan,
            "validation_mean_jain":
                np.nan,
            "validation_mean_redundancy":
                np.nan,
            "validation_pf_convergence":
                np.nan,
            "is_best":
                0,
        }


        should_validate = (
            epoch == 1
            or epoch
            % VALIDATE_EVERY
            == 0
            or epoch
            == MAX_EPOCHS
        )

        if should_validate:
            (
                validation_summary,
                validation_frame,
            ) = evaluate_validation(
                model,
                batch_size=validation_batch_size,
            )

            validation_gm = float(
                validation_summary[
                    "mean_gm_rate"
                ]
            )

            scheduler.step(
                validation_gm
            )

            epoch_record.update({
                "validation_evaluated":
                    1,
                "validation_mean_gm_rate":
                    validation_gm,
                "validation_mean_efficiency":
                    float(
                        validation_summary[
                            "mean_pf_efficiency_vs_search"
                        ]
                    ),
                "validation_mean_p5_rate":
                    float(
                        validation_summary[
                            "mean_p5_rate"
                        ]
                    ),
                "validation_mean_jain":
                    float(
                        validation_summary[
                            "mean_jain"
                        ]
                    ),
                "validation_mean_redundancy":
                    float(
                        validation_summary[
                            "mean_selected_set_redundancy"
                        ]
                    ),
                "validation_pf_convergence":
                    float(
                        validation_summary[
                            "pf_convergence_rate"
                        ]
                    ),
            })

            improved = (
                validation_gm
                > best_validation_gm
                + 1e-12
            )

            if improved:
                best_validation_gm = validation_gm
                best_epoch = epoch
                evaluations_without_improvement = 0

                epoch_record[
                    "is_best"
                ] = 1

                validation_frame.to_csv(
                    best_validation_csv_path,
                    index=False,
                )

                best_payload = {
                    "model_name":
                        model_name,
                    "seed":
                        seed,
                    "epoch":
                        epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "best_validation_gm":
                        best_validation_gm,
                    "validation_summary":
                        validation_summary,
                    "normalization": {
                        "mu":
                            MU_CLEAN,
                        "sd":
                            SD_CLEAN,
                    },
                    "architecture": {
                        "name":
                            model_name,
                        "parameter_count":
                            parameter_count,
                        "graph_edges":
                            False,
                        "message_passing":
                            False,
                        "overlap_conditioned_attention":
                            False,
                    },
                    "objective": {
                        "beam":
                            "BCEWithLogitsLoss",
                        "association":
                            "CrossEntropyLoss",
                        "association_weight":
                            ASSOCIATION_LOSS_WEIGHT,
                    },
                    "selection_split":
                        "clean_validation_only",
                    "selection_metric":
                        "mean_validation_gm_rate",
                    "pf_refinement_iterations":
                        FINAL_PF_ITERATIONS,
                    "test_evaluated":
                        False,
                }

                atomic_torch_save(
                    best_checkpoint_path,
                    best_payload,
                )

            else:
                evaluations_without_improvement += 1


            print(
                f"{model_name} | seed {seed} | "
                f"epoch {epoch:02d}/{MAX_EPOCHS} | "
                f"loss {mean_total_loss:.5f} | "
                f"val GM {validation_gm:.8e} | "
                f"eff "
                f"{validation_summary['mean_pf_efficiency_vs_search']:.6f} | "
                f"red "
                f"{validation_summary['mean_selected_set_redundancy']:.6f} | "
                f"best epoch {best_epoch}"
            )

        else:
            print(
                f"{model_name} | seed {seed} | "
                f"epoch {epoch:02d}/{MAX_EPOCHS} | "
                f"loss {mean_total_loss:.5f}"
            )


        history.append(
            epoch_record
        )

        pd.DataFrame(
            history
        ).to_csv(
            history_csv_path,
            index=False,
        )

        latest_payload = {
            "model_name":
                model_name,
            "parameter_count":
                parameter_count,
            "seed":
                seed,
            "epoch":
                epoch,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "scheduler_state_dict":
                scheduler.state_dict(),
            "scaler_state_dict":
                (
                    scaler.state_dict()
                    if USE_CUDA
                    else None
                ),
            "best_validation_gm":
                best_validation_gm,
            "best_epoch":
                best_epoch,
            "evaluations_without_improvement":
                evaluations_without_improvement,
            "history":
                history,
            "normalization": {
                "mu":
                    MU_CLEAN,
                "sd":
                    SD_CLEAN,
            },
            "test_evaluated":
                False,
        }

        atomic_torch_save(
            latest_checkpoint_path,
            latest_payload,
        )


        if (
            epoch
            >= MIN_EPOCHS
            and evaluations_without_improvement
            >= EARLY_STOPPING_PATIENCE_EVALS
        ):
            stopped_early = True

            print(
                f"{model_name} seed {seed}: "
                f"early stopping at epoch {epoch}"
            )

            break


    if not best_checkpoint_path.exists():
        raise RuntimeError(
            f"No validation-selected checkpoint for "
            f"{model_name} seed {seed}"
        )

    best_checkpoint = safe_torch_load(
        best_checkpoint_path,
        map_location="cpu",
    )

    best_checkpoint_sha256 = sha256_file(
        best_checkpoint_path
    )

    complete_payload = {
        "complete":
            True,
        "model_name":
            model_name,
        "parameter_count":
            parameter_count,
        "seed":
            seed,
        "last_epoch_completed":
            int(
                last_epoch_completed
            ),
        "best_epoch":
            int(
                best_checkpoint[
                    "epoch"
                ]
            ),
        "best_validation_gm":
            float(
                best_checkpoint[
                    "best_validation_gm"
                ]
            ),
        "best_validation_summary":
            best_checkpoint[
                "validation_summary"
            ],
        "best_checkpoint":
            str(
                best_checkpoint_path
            ),
        "best_checkpoint_sha256":
            best_checkpoint_sha256,
        "latest_checkpoint":
            str(
                latest_checkpoint_path
            ),
        "history_csv":
            str(
                history_csv_path
            ),
        "best_validation_group_csv":
            str(
                best_validation_csv_path
            ),
        "stopped_early":
            bool(
                stopped_early
            ),
        "training_seconds_this_invocation":
            float(
                time.time()
                - run_start
            ),
        "device_this_invocation":
            str(
                DEVICE
            ),
        "selection_split":
            "clean_validation_only",
        "test_evaluated":
            False,
    }

    atomic_json_write(
        complete_json_path,
        complete_payload,
    )

    print(
        f"{model_name} seed {seed} complete ✅ | "
        f"best epoch {complete_payload['best_epoch']} | "
        f"val GM "
        f"{complete_payload['best_validation_gm']:.8e}"
    )


    del model
    del optimizer
    del scheduler
    del scaler

    if USE_CUDA:
        torch.cuda.empty_cache()

    return complete_payload


# ------------------------------------------------------------
# Run every model and seed
# ------------------------------------------------------------
print(
    "\n[3/6] Running/resuming matched baseline training..."
)

for model_name in MODEL_NAMES:
    print(
        "\n"
        + "=" * 108
    )
    print(
        f"MODEL: {model_name} | "
        f"parameters "
        f"{MODEL_PARAMETER_COUNTS[model_name]:,}"
    )
    print(
        "=" * 108
    )

    for seed in SEEDS:
        train_one_run(
            model_name,
            seed,
        )

        completed_pairs = []

        for progress_model in MODEL_NAMES:
            for progress_seed in SEEDS:
                complete_path = (
                    RUN_ROOT
                    / progress_model
                    / f"seed_{progress_seed}"
                    / "complete.json"
                )

                if not complete_path.exists():
                    continue

                try:
                    with open(
                        complete_path,
                        "r",
                        encoding="utf-8",
                    ) as handle:
                        progress_payload = json.load(
                            handle
                        )

                    if bool(
                        progress_payload.get(
                            "complete",
                            False,
                        )
                    ):
                        completed_pairs.append({
                            "model_name":
                                progress_model,
                            "seed":
                                progress_seed,
                        })

                except Exception:
                    pass


        atomic_json_write(
            MASTER_PROGRESS_JSON,
            {
                "required_models":
                    MODEL_NAMES,
                "required_seeds":
                    SEEDS,
                "completed_model_seed_pairs":
                    completed_pairs,
                "completed_count":
                    len(
                        completed_pairs
                    ),
                "required_count":
                    len(
                        MODEL_NAMES
                    )
                    * len(
                        SEEDS
                    ),
                "test_evaluated":
                    False,
                "run_root":
                    str(
                        RUN_ROOT
                    ),
            },
        )


# ------------------------------------------------------------
# Build final validation summary
# ------------------------------------------------------------
print(
    "\n[4/6] Building matched-baseline validation summary..."
)

summary_rows = []

for model_name in MODEL_NAMES:
    for seed in SEEDS:
        complete_path = (
            RUN_ROOT
            / model_name
            / f"seed_{seed}"
            / "complete.json"
        )

        assert complete_path.exists(), (
            f"Missing completion record: {complete_path}"
        )

        with open(
            complete_path,
            "r",
            encoding="utf-8",
        ) as handle:
            complete_payload = json.load(
                handle
            )

        assert bool(
            complete_payload[
                "complete"
            ]
        )

        validation_summary = complete_payload[
            "best_validation_summary"
        ]

        summary_rows.append({
            "model_name":
                model_name,
            "parameter_count":
                int(
                    complete_payload[
                        "parameter_count"
                    ]
                ),
            "seed":
                seed,
            "best_epoch":
                int(
                    complete_payload[
                        "best_epoch"
                    ]
                ),
            "best_validation_gm":
                float(
                    complete_payload[
                        "best_validation_gm"
                    ]
                ),
            "validation_efficiency":
                float(
                    validation_summary[
                        "mean_pf_efficiency_vs_search"
                    ]
                ),
            "validation_p5_rate":
                float(
                    validation_summary[
                        "mean_p5_rate"
                    ]
                ),
            "validation_jain":
                float(
                    validation_summary[
                        "mean_jain"
                    ]
                ),
            "validation_redundancy":
                float(
                    validation_summary[
                        "mean_selected_set_redundancy"
                    ]
                ),
            "validation_pf_convergence":
                float(
                    validation_summary[
                        "pf_convergence_rate"
                    ]
                ),
            "best_checkpoint":
                complete_payload[
                    "best_checkpoint"
                ],
            "best_checkpoint_sha256":
                complete_payload[
                    "best_checkpoint_sha256"
                ],
            "test_evaluated":
                False,
        })


summary_frame = pd.DataFrame(
    summary_rows
)

summary_frame.to_csv(
    VALIDATION_SUMMARY_CSV,
    index=False,
)


aggregate = {
    "protocol":
        "clean receiver-ID-disjoint validation",
    "training_type":
        "supervised expert imitation",
    "models": {},
    "selection_split":
        "clean validation only",
    "selection_metric":
        "mean validation geometric-mean user rate",
    "test_loaded_or_evaluated":
        False,
    "search_reference_is_optimum":
        False,
}

for model_name in MODEL_NAMES:
    selected = summary_frame[
        summary_frame[
            "model_name"
        ] == model_name
    ]

    aggregate[
        "models"
    ][
        model_name
    ] = {
        "parameter_count":
            int(
                MODEL_PARAMETER_COUNTS[
                    model_name
                ]
            ),
        "n_seeds":
            len(
                selected
            ),
        "validation_gm_mean":
            float(
                selected[
                    "best_validation_gm"
                ].mean()
            ),
        "validation_gm_std":
            float(
                selected[
                    "best_validation_gm"
                ].std(
                    ddof=1
                )
            ),
        "validation_efficiency_mean":
            float(
                selected[
                    "validation_efficiency"
                ].mean()
            ),
        "validation_efficiency_std":
            float(
                selected[
                    "validation_efficiency"
                ].std(
                    ddof=1
                )
            ),
        "validation_redundancy_mean":
            float(
                selected[
                    "validation_redundancy"
                ].mean()
            ),
        "validation_pf_convergence_mean":
            float(
                selected[
                    "validation_pf_convergence"
                ].mean()
            ),
    }


atomic_json_write(
    VALIDATION_AGGREGATE_JSON,
    aggregate,
)


# ------------------------------------------------------------
# Curves
# ------------------------------------------------------------
print(
    "\n[5/6] Generating training and validation curves..."
)

figure = plt.figure(
    figsize=(
        10.0,
        6.0,
    )
)

axis = figure.add_subplot(
    111
)

for model_name in MODEL_NAMES:
    for seed in SEEDS:
        history_path = (
            RUN_ROOT
            / model_name
            / f"seed_{seed}"
            / "history.csv"
        )

        history = pd.read_csv(
            history_path
        )

        axis.plot(
            history[
                "epoch"
            ],
            history[
                "train_total_loss"
            ],
            alpha=0.65,
            label=(
                f"{model_name} seed {seed}"
            ),
        )

axis.set_xlabel(
    "Epoch"
)

axis.set_ylabel(
    "Training objective"
)

axis.set_title(
    "Matched clean learned-baseline training loss"
)

axis.grid(
    alpha=0.25
)

axis.legend(
    fontsize=7,
    ncol=2,
)

figure.tight_layout()

figure.savefig(
    LOSS_FIGURE_PNG,
    dpi=300,
    bbox_inches="tight",
)

figure.savefig(
    LOSS_FIGURE_PDF,
    bbox_inches="tight",
)

plt.close(
    figure
)


figure = plt.figure(
    figsize=(
        10.0,
        6.0,
    )
)

axis = figure.add_subplot(
    111
)

for model_name in MODEL_NAMES:
    for seed in SEEDS:
        history_path = (
            RUN_ROOT
            / model_name
            / f"seed_{seed}"
            / "history.csv"
        )

        history = pd.read_csv(
            history_path
        )

        evaluated = history[
            history[
                "validation_evaluated"
            ] == 1
        ]

        axis.plot(
            evaluated[
                "epoch"
            ],
            evaluated[
                "validation_mean_efficiency"
            ],
            marker="o",
            markersize=3,
            alpha=0.7,
            label=(
                f"{model_name} seed {seed}"
            ),
        )

axis.set_xlabel(
    "Epoch"
)

axis.set_ylabel(
    "Validation PF efficiency versus search reference"
)

axis.set_title(
    "Matched clean learned-baseline validation"
)

axis.grid(
    alpha=0.25
)

axis.legend(
    fontsize=7,
    ncol=2,
)

figure.tight_layout()

figure.savefig(
    VALIDATION_FIGURE_PNG,
    dpi=300,
    bbox_inches="tight",
)

figure.savefig(
    VALIDATION_FIGURE_PDF,
    bbox_inches="tight",
)

plt.close(
    figure
)


# ------------------------------------------------------------
# Final report
# ------------------------------------------------------------
print(
    "\n[6/6] Final scientific-control audit..."
)

print("\n" + "=" * 108)
print("CELL 220S COMPLETE")
print("=" * 108)

print("\nMATCHED BASELINE VALIDATION RESULTS")

for model_name in MODEL_NAMES:
    selected = summary_frame[
        summary_frame[
            "model_name"
        ] == model_name
    ]

    print(
        f"{model_name:18s} | "
        f"params "
        f"{MODEL_PARAMETER_COUNTS[model_name]:,} | "
        f"GM "
        f"{selected['best_validation_gm'].mean():.8e} "
        f"+/- "
        f"{selected['best_validation_gm'].std(ddof=1):.8e} | "
        f"eff "
        f"{selected['validation_efficiency'].mean():.6f} "
        f"+/- "
        f"{selected['validation_efficiency'].std(ddof=1):.6f} | "
        f"red "
        f"{selected['validation_redundancy'].mean():.6f}"
    )


print("\nBEST CHECKPOINTS")

for _, row in summary_frame.iterrows():
    print(
        f"{row['model_name']:18s} | "
        f"seed {int(row['seed']):2d} | "
        f"epoch {int(row['best_epoch']):2d} | "
        f"GM {row['best_validation_gm']:.8e} | "
        f"eff {row['validation_efficiency']:.6f}"
    )


print("\nOUTPUTS")
print(f"Run root          : {RUN_ROOT}")
print(f"Validation summary: {VALIDATION_SUMMARY_CSV}")
print(f"Aggregate JSON    : {VALIDATION_AGGREGATE_JSON}")
print(f"Loss figure       : {LOSS_FIGURE_PDF}")
print(f"Validation figure : {VALIDATION_FIGURE_PDF}")
print(f"Progress JSON     : {MASTER_PROGRESS_JSON}")


print("\nSCIENTIFIC CONTROL")
print("Same clean train groups         : YES")
print("Same clean validation groups    : YES")
print("Same expert targets             : YES")
print("Same objective                  : YES")
print("Same PF refinement              : YES")
print("Same five seeds                 : YES")
print("Validation-only selection       : YES")
print("Test groups loaded/evaluated    : NO")
print("Search reference is optimum     : NO")
print("MAPPO/critic/GAE/CTDE used      : NO")

print(
    "\nAll ten validation-selected matched baseline checkpoints "
    "are ready. The next cell may evaluate them on the clean "
    "held-out test exactly once and compare them with the proposed "
    "five-seed checkpoints."
)

print("\nCell 220S done ✅")