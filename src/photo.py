import base64
import io
import json
import os
import urllib.request

from PIL import Image
from src.config import OLLAMA_HOST


def describe_photo(data):
    if len(data) > 8_000_000:
        raise ValueError("Photo limitée à 8 Mo.")
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ("PNG", "JPEG") or image.width * image.height > 20_000_000:
            raise ValueError("Choisir une photo JPEG ou PNG de moins de 20 mégapixels.")
        image.thumbnail((1024, 1024))
        output = io.BytesIO()
        image.convert("RGB").save(output, format="JPEG")
    payload = {"model": os.getenv("MAINTIDOC_VISION_MODEL", "qwen3-vl:2b-instruct"), "stream": False,
               "prompt": "Décris uniquement les éléments visibles du panneau : couleurs, libellés lisibles et positions. Signale les incertitudes. Aucun diagnostic.",
               "images": [base64.b64encode(output.getvalue()).decode("ascii")]}
    request = urllib.request.Request(OLLAMA_HOST.rstrip("/") + "/api/generate",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.load(response)["response"]
