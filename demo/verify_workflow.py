"""Run the professor's example against the indexed demo PDF and local services."""
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import maintenance
from src.config import CAPTION_MODEL_NAME, CLIP_MODEL_NAME, PG_CONFIG, ROOT_DIR, TEXT_MODEL_NAME
from src.model_manager import ModelManager
from src.photo import describe_photo
from src.rag_agent import MaintiDocAgent
from src.vector_store import VectorStore


def main():
    source = "manuel-pompe-demo.pdf"
    store = VectorStore(PG_CONFIG)
    if not store.connect() or not store.has_document(source):
        raise SystemExit("Indexer le manuel POMPE-DEMO dans PostgreSQL depuis Streamlit.")
    observation = describe_photo((ROOT_DIR / "demo/pupitre-demo.png").read_bytes())
    print("Observation visuelle :", observation, flush=True)
    question = (
        "Que signifie le voyant orange V2 sur cette photo selon le manuel ? "
        "Consulte les dernières interventions et prépare un brouillon pour consigner cette observation. "
        "Cite la page et les identifiants des interventions.\nObservation visuelle : " + observation
    )
    with TemporaryDirectory() as tmp, patch.dict(os.environ, MAINTIDOC_STATE_DIR=tmp):
        maintenance.init_local()
        models = ModelManager(TEXT_MODEL_NAME, CLIP_MODEL_NAME, CAPTION_MODEL_NAME)
        agent = MaintiDocAgent(store, models, source, "français")
        answer, evidence = agent.review_observation(question, asset="POMPE-DEMO")
        print(answer, flush=True)
        assert any(r["source"] == source and r["page"] == 1 for r in evidence["text"]), "Page du manuel absente"
        assert {r["id"] for r in evidence.get("history", [])} == {"DEMO-001", "DEMO-002"}, "Historique absent"
        assert len(maintenance.pending("POMPE-DEMO")) == 1, "Brouillon manquant ou dupliqué"
        assert not maintenance.issued("POMPE-DEMO"), "Ticket créé avant validation"
        print("Page 1 retrouvée, deux interventions consultées, un brouillon, zéro ticket créé.")


if __name__ == "__main__":
    main()
