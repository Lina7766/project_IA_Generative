from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import (
    CAPTION_MODEL_NAME,
    CLIP_MODEL_NAME,
    FALLBACK_DB,
    IMAGE_DIR,
    PG_CONFIG,
    TEXT_MODEL_NAME,
    UPLOAD_DIR,
)
from src.model_manager import ModelManager
from src.pdf_processor import PDFProcessor
from src.rag_agent import MaintiDocAgent
from src.vector_store import VectorStore


st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")


@st.cache_resource(show_spinner=False)
def load_models():
    return ModelManager(TEXT_MODEL_NAME, CLIP_MODEL_NAME, CAPTION_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_store():
    store = VectorStore(PG_CONFIG, FALLBACK_DB)
    store.connect()
    return store


models = load_models()
store = load_store()

st.title("🔧 MaintiDoc")
st.caption("Assistant documentaire RAG multimodal pour la maintenance")

with st.sidebar:
    st.header("Configuration")
    st.markdown(
        f"- Base vectorielle: **{store.mode}**\n"
        "- Embeddings texte: **all-MiniLM-L6-v2**\n"
        "- Embeddings images: **CLIP**\n"
        "- Génération: **Ollama / Qwen**"
    )
    st.divider()
    st.markdown("### Statut")
    st.info(
        "MaintiDoc propose des réponses documentaires. "
        "Il ne pilote aucun équipement."
    )

upload_tab, question_tab = st.tabs(["📄 Document", "💬 Question"])

with upload_tab:
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader("Choisir un PDF technique", type=["pdf"])
    with col2:
        use_default = st.button("Utiliser “Attention is all you need.pdf”")

    pdf_path = None
    if uploaded:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = UPLOAD_DIR / uploaded.name
        pdf_path.write_bytes(uploaded.getvalue())
    elif use_default:
        candidate = ROOT / "attention is all you need.pdf"
        if candidate.exists():
            pdf_path = candidate

    if pdf_path:
        st.success(f"PDF sélectionné: `{pdf_path.name}`")
        if st.button("Extraire, décrire et indexer", type="primary"):
            progress = st.progress(0, text="Extraction du PDF...")
            processor = PDFProcessor(IMAGE_DIR)
            extracted = processor.extract(pdf_path)
            chunks = extracted["text"] + extracted["table"]

            store.clear_document(pdf_path.name)

            if chunks:
                progress.progress(25, text="Création des embeddings texte...")
                embeddings = models.embed_text([chunk["content"] for chunk in chunks])
                store.add_chunks(chunks, embeddings)

            image_descriptions = []
            total_images = len(extracted["image"])
            for index, image in enumerate(extracted["image"], start=1):
                progress.progress(
                    25 + int(75 * index / max(total_images, 1)),
                    text=f"Traitement image {index}/{total_images}",
                )
                caption = models.describe_image(image["image_path"])
                clip_embedding = models.embed_image(image["image_path"])
                store.add_image(image, clip_embedding, caption)
                image_descriptions.append((image, caption))

            st.session_state["index_ready"] = True
            st.session_state["selected_pdf"] = pdf_path.name
            progress.progress(100, text="Indexation terminée")
            st.success(
                f"{len(extracted['text'])} passages texte, "
                f"{len(extracted['table'])} tableaux et "
                f"{len(extracted['image'])} images indexés."
            )

            if image_descriptions:
                st.subheader("Images et descriptions générées")
                grid = st.columns(3)
                for index, (image, caption) in enumerate(image_descriptions):
                    with grid[index % 3]:
                        st.image(image["image_path"], caption=f"Page {image['page']}: {caption}")

with question_tab:
    if not st.session_state.get("index_ready"):
        st.warning("Chargez puis indexez un PDF dans l’onglet Document.")
    else:
        st.caption(f"Index actif: `{st.session_state.get('selected_pdf', '')}`")
        question = st.text_input(
            "Votre question technique",
            placeholder="Exemple : Quels sont les composants principaux décrits dans la figure ?",
        )
        mode = st.segmented_control(
            "Orchestration",
            options=["Agent LangChain", "RAG direct"],
            default="Agent LangChain",
        )
        if st.button("Poser la question", type="primary") and question.strip():
            with st.spinner("Recherche dans les textes, tableaux et images..."):
                agent = MaintiDocAgent(store, models)
                if mode == "Agent LangChain":
                    answer, retrieved = agent.ask_langchain(question)
                else:
                    answer, retrieved = agent.ask(question)

            st.subheader("Réponse")
            st.markdown(answer)

            st.subheader("Sources retrouvées")
            text_sources = retrieved["text"]
            image_sources = retrieved["images"]
            if text_sources:
                for source in text_sources:
                    with st.expander(
                        f"{source['kind'].capitalize()} — {source['source']} — page {source['page']} "
                        f"(score {source['score']:.3f})"
                    ):
                        st.write(source["content"])
            if image_sources:
                cols = st.columns(min(3, len(image_sources)))
                for index, source in enumerate(image_sources):
                    with cols[index % len(cols)]:
                        st.image(
                            source["image_path"],
                            caption=(
                                f"{source['source']} — page {source['page']} "
                                f"(score {source['score']:.3f})"
                            ),
                        )
                        st.caption(source.get("description", source.get("content", "")))
