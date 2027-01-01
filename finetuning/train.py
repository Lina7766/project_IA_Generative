"""Train the French maintenance query encoder and evaluate document retrieval."""

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from src.config import TEXT_MODEL_NAME
from src.query_adapter import BASE_REVISION, load_query_encoder


class LowRankUpdate(nn.Module):
    def __init__(self, weight, rank=4):
        super().__init__()
        self.down = nn.Parameter(torch.randn(rank, weight.shape[1]) * 0.02)
        self.up = nn.Parameter(torch.zeros(weight.shape[0], rank))

    def forward(self, weight):
        return weight + self.up @ self.down


def questions(rows):
    pairs = [(row[key], i) for i, row in enumerate(rows) for key in ("question_1", "question_2")]
    texts, labels = zip(*pairs)
    return list(texts), torch.tensor(labels)


def evaluate(model, rows, passages):
    texts, labels = questions(rows)
    test = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "test"])
    mask = torch.isin(labels, test)
    queries = [text for text, keep in zip(texts, mask) if keep]
    vectors = model.encode(queries, normalize_embeddings=True, convert_to_tensor=True)
    order = (vectors @ passages.T).argsort(dim=1, descending=True)
    ranks = (order == labels[mask, None]).nonzero()[:, 1] + 1
    return {"queries": len(queries), "top1_hits": int((ranks == 1).sum()),
            "top3_hits": int((ranks <= 3).sum()), "mrr": round(ranks.float().reciprocal().mean().item(), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("finetuning/artifacts"))
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate the saved adapter without training")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    with Path(__file__).with_name("examples.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    model = SentenceTransformer(TEXT_MODEL_NAME, revision=BASE_REVISION, device="cpu")
    passages = model.encode([r["passage"] for r in rows], normalize_embeddings=True, convert_to_tensor=True)
    baseline = evaluate(model, rows, passages)
    if args.evaluate_only:
        adapted = load_query_encoder(TEXT_MODEL_NAME, args.output / "query.safetensors").cpu()
        print(json.dumps({"baseline": baseline, "adapted": evaluate(adapted, rows, passages)}, indent=2))
        return
    train_rows = [r for r in rows if r["split"] == "train"]
    train_vectors = passages[[i for i, r in enumerate(rows) if r["split"] == "train"]].clone()
    texts, labels = questions(train_rows)
    model.requires_grad_(False)
    updates = {}
    for name, layer in list(model[0].auto_model.named_modules()):
        if name.endswith(("attention.self.query", "attention.self.value")):
            update = LowRankUpdate(layer.weight)
            parametrize.register_parametrization(layer, "weight", update)
            updates[name] = update
    if not updates:
        raise RuntimeError("MiniLM attention projections were not found")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    model.eval()  # Disable dropout while optimizing the adapter.
    for epoch in range(10):
        total = 0.0
        for batch in torch.randperm(len(texts)).split(8):
            inputs = model.tokenizer([texts[i] for i in batch], padding=True, truncation=True, return_tensors="pt")
            vectors = F.normalize(model(dict(inputs))["sentence_embedding"])
            loss = F.cross_entropy(vectors @ train_vectors.T / 0.07, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Epoch {epoch + 1}: loss {total / len(texts):.4f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = {f"{name}.{key}": value for name, update in updates.items() for key, value in update.state_dict().items()}
    save_file(weights, str(args.output / "query.safetensors"),
              metadata={"model": TEXT_MODEL_NAME, "revision": BASE_REVISION})
    metrics = {"candidate_passages": len(rows), "training_queries": len(texts),
               "trainable_parameters": sum(v.numel() for v in weights.values()),
               "baseline": baseline, "adapted": evaluate(model, rows, passages)}
    print(json.dumps(metrics, indent=2))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
