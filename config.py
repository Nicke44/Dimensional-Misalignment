import os
import torch
from pathlib import Path

# =====================================================================
# DIRECTORY STRUCTURE & PATHS
# =====================================================================
# Resolves the absolute path to the root of the project (LinguaLens_Thesis)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
COMPLEX_TEXTS_PATH = DATA_DIR / "complex_texts.txt"

# Model Paths
MODELS_DIR = BASE_DIR / "models"
SAE_CHECKPOINTS_DIR = MODELS_DIR / "sae_checkpoints"
DEBERTA_FINETUNED_DIR = MODELS_DIR / "deberta_finetuned"

# Output Paths
OUTPUTS_DIR = BASE_DIR / "outputs"
FEATURE_MAP_PATH = OUTPUTS_DIR / "feature_maps" / "lingualens_feature_map_FRC.csv"
DECODED_CASES_PATH = OUTPUTS_DIR / "decoded_cases" / "complex_cases_decoded_advanced.csv"
CORRELATIONS_PATH = OUTPUTS_DIR / "correlations" / "linear_illusion_results.csv"

# =====================================================================
# MODEL CONFIGURATIONS & HYPERPARAMETERS
# =====================================================================
# 1. LLaMA 3.1 8B (The Generator)
LLM_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B"
LLM_DTYPE = torch.bfloat16  # Hardware acceleration natively supported by Ada RTX
MAX_SEQ_LENGTH = 256        # Strict truncation constraint to guarantee VRAM stability

# 2. DeBERTa v3 Large (The Classifier / Reader)
# Replace with the path to your locally fine-tuned detector if needed
DETECTOR_MODEL_ID = "microsoft/deberta-v3-large" 

# 3. Sparse Auto-Encoders (LinguaLens Framework)
TARGET_LAYERS = [0, 8, 15, 30]
TOP_K_NEURONS = 10          # Number of neurons to extract for known linguistic features
TOP_K_UNMAPPED = 10         # Number of 'Dark Matter' neurons to isolate per layer

# =====================================================================
# HARDWARE & EXECUTION CONFIGURATIONS
# =====================================================================
# Automatic device placement
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Batching optimized for 48GB VRAM (Adjustable during testing)
BATCH_SIZE_SAE_EXTRACT = 32
BATCH_SIZE_DETECTOR = 64