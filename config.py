import os, sys
from pathlib import Path
from dotenv import load_dotenv

def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent

load_dotenv(get_app_dir() / ".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "")
DEEPSEEK_MODEL_NAME = os.getenv("DEEPSEEK_MODEL_NAME", "")
DEEPSEEK_DEFAULT_MODE = os.getenv("DEEPSEEK_DEFAULT_MODE", "api")
OUTPUT_DATASET_JSON = os.getenv("OUTPUT_DATASET_JSON", "output_dataset.json")
FINETUNED_MODEL_DIR = os.getenv("FINETUNED_MODEL_DIR", "models/fine_tuned_deepseek_ocr")
DATASET_META_JSON = os.getenv("DATASET_META_JSON", "dataset_meta.json")