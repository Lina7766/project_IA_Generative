from __future__ import annotations

from pathlib import Path

import numpy as np


class ModelManager:
    def __init__(self, text_model: str, clip_model: str, caption_model: str):
        self.text_model_name = text_model
        self.clip_model_name = clip_model
        self.caption_model_name = caption_model
        self._text_model = None
        self._query_model = None
        self._clip = None
        self._clip_processor = None
        self._caption = None
        self._caption_processor = None

    def text_model(self):
        if self._text_model is None:
            from sentence_transformers import SentenceTransformer
            self._text_model = SentenceTransformer(self.text_model_name)
        return self._text_model

    def embed_text(self, texts: list[str]) -> np.ndarray:
        vectors = self.text_model().encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str, adapted: bool = False) -> np.ndarray:
        if not adapted:
            return self.embed_text([query])[0]
        if self._query_model is None:
            from src.config import QUERY_ADAPTER
            from src.query_adapter import load_query_encoder
            self._query_model = load_query_encoder(self.text_model_name, QUERY_ADAPTER)
        vector = self._query_model.encode(query, normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32)

    def clip_models(self):
        if self._clip is None:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            self._clip = CLIPModel.from_pretrained(self.clip_model_name)
            self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self._clip.eval()
        return self._clip, self._clip_processor

    def embed_image(self, image_path: str | Path) -> np.ndarray:
        import torch
        from PIL import Image

        clip, processor = self.clip_models()
        with torch.no_grad():
            inputs = processor(images=Image.open(image_path).convert("RGB"), return_tensors="pt")
            vectors = clip.get_image_features(**inputs)
            if not isinstance(vectors, torch.Tensor):
                vectors = vectors.pooler_output
            vectors = vectors / vectors.norm(p=2, dim=-1, keepdim=True)
        return vectors.cpu().numpy()[0].astype(np.float32)

    def embed_visual_text(self, text: str) -> np.ndarray:
        import torch

        clip, processor = self.clip_models()
        with torch.no_grad():
            inputs = processor(text=[text], return_tensors="pt", truncation=True)
            vectors = clip.get_text_features(**inputs)
            if not isinstance(vectors, torch.Tensor):
                vectors = vectors.pooler_output
            vectors = vectors / vectors.norm(p=2, dim=-1, keepdim=True)
        return vectors.cpu().numpy()[0].astype(np.float32)

    def describe_image(self, image_path: str | Path) -> str:
        try:
            import torch
            from PIL import Image
            from transformers import BlipForConditionalGeneration, BlipProcessor

            if self._caption is None:
                self._caption = BlipForConditionalGeneration.from_pretrained(self.caption_model_name)
                self._caption_processor = BlipProcessor.from_pretrained(self.caption_model_name)
                self._caption.eval()

            image = Image.open(image_path).convert("RGB")
            inputs = self._caption_processor(images=image, return_tensors="pt")
            with torch.no_grad():
                ids = self._caption.generate(**inputs, max_new_tokens=80)
            return self._caption_processor.decode(ids[0], skip_special_tokens=True).strip()
        except Exception as exc:
            return f"Image extraite du PDF (description automatique indisponible: {type(exc).__name__})"
