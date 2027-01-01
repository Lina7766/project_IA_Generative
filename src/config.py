from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
QUERY_ADAPTER = ROOT_DIR / "finetuning" / "artifacts" / "query.safetensors"
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
IMAGE_DIR = ROOT_DIR / "data" / "images"
FALLBACK_DB = ROOT_DIR / "data" / "fallback_index.npz"

TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CAPTION_MODEL_NAME = "Salesforce/blip-image-captioning-base"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:latest")

PG_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "127.0.0.1"),
    "port": int(os.getenv("POSTGRES_PORT", "55432")),
    "dbname": os.getenv("POSTGRES_DB", "maintidoc"),
    "user": os.getenv("POSTGRES_USER", "maintidoc"),
    "password": os.getenv("POSTGRES_PASSWORD", "maintidoc"),
}
