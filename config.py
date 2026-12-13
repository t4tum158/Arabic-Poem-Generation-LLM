"""Shared settings for the Arabic poem generation project.

Every script imports its paths and model settings from here so that the
notebooks, the command-line scripts and the Gradio app stay consistent.
"""

import os

# Root folder for data, adapters and results. Override with the
# ARABIC_POETRY_ROOT environment variable (for example a Google Drive path).
ROOT = os.environ.get("ARABIC_POETRY_ROOT", os.path.join(os.path.dirname(__file__), "..", "outputs"))

DATA_DIR = os.path.join(ROOT, "data")
DATASET_DIR = os.path.join(DATA_DIR, "arabic_poetry_train_validation")
BASELINE_DIR = os.path.join(ROOT, "baseline")
CKPT_DIR = os.path.join(ROOT, "lora_checkpoints")
ADAPTER_DIR = os.environ.get("ARABIC_POETRY_ADAPTER", os.path.join(ROOT, "lora_adapter"))
RESULTS_DIR = os.path.join(ROOT, "results")

# Source dataset on the Hugging Face Hub.
DATASET_NAME = "arbml/Ashaar_dataset"

# Base model: Llama 3 8B Instruct, pre-quantized to 4 bits.
MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"

SEED = 42

# Generation settings (same for the baseline and the fine-tuned model).
MAX_NEW_TOKENS = 600
TEMPERATURE = 0.8
TOP_P = 0.9
