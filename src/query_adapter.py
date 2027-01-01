from pathlib import Path

BASE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_query_encoder(model_name: str, adapter: Path):
    import torch
    from safetensors import safe_open
    from sentence_transformers import SentenceTransformer

    with safe_open(str(adapter), framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        if metadata.get("model") != model_name or metadata.get("revision") != BASE_REVISION:
            raise ValueError("Adaptateur incompatible avec le modèle de recherche")
        model = SentenceTransformer(model_name, revision=BASE_REVISION)
        with torch.no_grad():
            for name, layer in model[0].auto_model.named_modules():
                if name.endswith(("attention.self.query", "attention.self.value")):
                    update = weights.get_tensor(f"{name}.up") @ weights.get_tensor(f"{name}.down")
                    layer.weight.add_(update.to(layer.weight))
    return model.eval()
