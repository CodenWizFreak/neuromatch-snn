"""
Configuration for BraTS Siamese Similarity Retrieval System.
All hyperparameters and paths are centralized here.
"""

import torch


class Config:
    # ── Paths ────────────────────────────────────────────────────────────────
    TRAIN_PATH = (
        "/kaggle/input/brats20-dataset-training-validation"
        "/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
    )
    PREPROCESSED_PATH = "/kaggle/working/preprocessed_slices/"
    CHECKPOINT_DIR = "checkpoints"
    OUTPUTS_DIR = "outputs"

    # ── Data ────────────────────────────────────────────────────────────────
    MODALITIES = ["flair", "t1", "t1ce", "t2"]
    IMG_SIZE = (96, 96)
    SLICE_RANGE = (70, 100)          # 30 axial slices per patient
    SLICES_PER_PATIENT = 8           # Sampled from SLICE_RANGE

    # ── Splits ──────────────────────────────────────────────────────────────
    TRAIN_SPLIT = 0.80
    VAL_SPLIT = 0.10
    TEST_SPLIT = 0.10
    RANDOM_STATE = 42

    # ── Training ────────────────────────────────────────────────────────────
    BATCH_SIZE = 24
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 0.01
    EARLY_STOP_PATIENCE = 5
    GRAD_CLIP_NORM = 1.0

    # ── Model ───────────────────────────────────────────────────────────────
    EMBEDDING_DIM = 128
    MARGIN = 1.0
    DROPOUT = 0.3

    # ── SNN / Encoding ──────────────────────────────────────────────────────
    NUM_STEPS = 100

    # ── Retrieval evaluation ────────────────────────────────────────────────
    GT_SIMILARITY_THRESHOLD = 0.85   # Pseudo-GT threshold
    TOP_K_VALUES = [5, 10, 20]
    RETRIEVAL_AGGREGATION = "mean"   # mean | max | median

    # ── Runtime ─────────────────────────────────────────────────────────────
    NUM_WORKERS = 4
    PIN_MEMORY = True
    MIXED_PRECISION = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __repr__(self) -> str:
        lines = [
            "Config:",
            f"  device            : {self.DEVICE}",
            f"  epochs            : {self.NUM_EPOCHS}",
            f"  batch_size        : {self.BATCH_SIZE}",
            f"  embedding_dim     : {self.EMBEDDING_DIM}",
            f"  img_size          : {self.IMG_SIZE}",
            f"  split             : {self.TRAIN_SPLIT}/{self.VAL_SPLIT}/{self.TEST_SPLIT}",
            f"  mixed_precision   : {self.MIXED_PRECISION}",
        ]
        return "\n".join(lines)


config = Config()
