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
    OLLAMA_MODEL,
    PG_CONFIG,
    QUERY_ADAPTER,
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
    adapted_search = st.toggle(
        "Recherche maintenance FR → EN (LoRA)", disabled=not QUERY_ADAPTER.is_file(),
        help="Utilise l’encodeur affiné pour rechercher des passages anglais avec une question en français.",
    )
    st.markdown(
        f"- Base vectorielle: **{store.mode}**\n"
        "- Embeddings texte: **all-MiniLM-L6-v2**\n"
        "- Embeddings images: **CLIP**\n"
        f"- Génération: **Ollama / {OLLAMA_MODEL}**"
    )
    st.divider()
    st.markdown("### Statut")
    st.info(
        "MaintiDoc propose des réponses documentaires. "
        "Il ne pilote aucun équipement."
    )

asset = st.sidebar.text_input("Équipement", value="POMPE-DEMO", max_chars=80).strip()
upload_tab, question_tab, work_tab = st.tabs(["📄 Document", "💬 Question", "Interventions et tickets"])

with upload_tab:
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader("Choisir un PDF technique", type=["pdf"])
    with col2:
        use_default = st.button("Utiliser “Attention is all you need.pdf”")
        use_demo = st.button("Utiliser le manuel POMPE-DEMO")

    pdf_path = None
    if uploaded:
        st.session_state["use_default_pdf"] = False
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        filename = Path(uploaded.name.replace("\\", "/")).name
        if Path(filename).suffix.lower() != ".pdf" or ":" in filename or not uploaded.getvalue().startswith(b"%PDF-"):
            st.error("Fichier PDF invalide.")
            st.stop()
        pdf_path = UPLOAD_DIR / filename
        pdf_path.write_bytes(uploaded.getvalue())
    elif use_default or use_demo or st.session_state.get("use_default_pdf"):
        if use_demo or use_default:
            st.session_state["demo_selected"] = use_demo
        candidate = (ROOT / "demo" / "manuel-pompe-demo.pdf" if st.session_state.get("demo_selected")
                     else ROOT / "attention is all you need.pdf")
        if candidate.exists():
            pdf_path = candidate
            st.session_state["use_default_pdf"] = True
            if use_default or use_demo:
                st.session_state["index_ready"] = store.has_document(candidate.name)
                st.session_state["selected_pdf"] = candidate.name

    if pdf_path:
        st.success(f"PDF sélectionné: `{pdf_path.name}`")
        if st.button("Extraire, décrire et indexer", type="primary"):
            progress = st.progress(0, text="Extraction du PDF...")
            processor = PDFProcessor(IMAGE_DIR)
            extracted = processor.extract(pdf_path)
            chunks = extracted["text"] + extracted["table"]

            image_descriptions = []
            image_vectors = []
            total_images = len(extracted["image"])
            for index, image in enumerate(extracted["image"], start=1):
                progress.progress(
                    25 + int(75 * index / max(total_images, 1)),
                    text=f"Traitement image {index}/{total_images}",
                )
                caption = models.describe_image(image["image_path"])
                if image.get("figure_caption"):
                    caption = f"{image['figure_caption']}\nDescription automatique : {caption}"
                clip_embedding = models.embed_image(image["image_path"])
                image_vectors.append(clip_embedding)
                chunks.append({
                    **image,
                    "chunk_id": f"{image['chunk_id']}-caption",
                    "kind": "caption",
                    "content": caption,
                })
                image_descriptions.append((image, caption))

            if chunks:
                progress.progress(100, text="Création des embeddings texte et indexation...")
                embeddings = models.embed_text([chunk["content"] for chunk in chunks])
                store.clear_document(pdf_path.name)
                store.add_chunks(chunks, embeddings)
                for (image, caption), vector in zip(image_descriptions, image_vectors):
                    store.add_image(image, vector, caption)
            else:
                st.error("Aucun contenu indexable dans ce PDF.")
                st.stop()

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
            options=["Agent LangChain", "Manuel + historique + brouillon", "RAG direct"],
            default="Agent LangChain",
        )
        language = st.selectbox("Langue de réponse", ["Français", "English", "Langue de la question"])
        photo = st.file_uploader("Photo du panneau (facultatif)", type=["jpg", "jpeg", "png"])
        if st.button("Poser la question", type="primary") and question.strip():
            with st.spinner("Recherche dans les textes, tableaux et images..."):
                answer_language = {"Français": "français", "English": "anglais"}.get(language)
                agent = MaintiDocAgent(store, models, st.session_state["selected_pdf"], answer_language,
                                      adapted_search=adapted_search)
                try:
                    if photo is not None:
                        from src.photo import describe_photo
                        observation = describe_photo(photo.getvalue())
                        st.write("Observation visuelle", observation)
                        question += "\nObservation automatique de la photo (à confirmer dans le manuel) : " + observation
                    if mode == "Manuel + historique + brouillon":
                        answer, retrieved = agent.review_observation(question, asset)
                    elif mode == "Agent LangChain":
                        answer, retrieved = agent.ask_langchain(question, asset=asset)
                    else:
                        answer, retrieved = agent.ask(question)
                except (OSError, ValueError, TimeoutError) as exc:
                    st.error(f"Connexion à Ollama impossible pour {OLLAMA_MODEL}. {exc}")
                    st.stop()

            st.subheader("Réponse")
            st.markdown(answer)
            for item in retrieved.get("history", []):
                st.write(f"{item['id']} · {item['date']} · {item['summary']}")
            for draft in retrieved.get("drafts", []):
                st.info(f"Brouillon {draft['id']} disponible dans Interventions et tickets.")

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

with work_tab:
    from src import maintenance
    from src.mcp_client import call

    if asset:
        st.subheader(f"Historique · {asset}")
        if st.button("Consulter les interventions"):
            records = call("intervention_history", asset=asset)
            if records:
                st.table(records)
            else:
                st.info("Aucune intervention enregistrée pour cet équipement.")
        with st.form("draft", clear_on_submit=True):
            summary = st.text_area("Résumé du brouillon", max_chars=4000)
            if st.form_submit_button("Préparer un brouillon") and summary.strip():
                draft = call("prepare_ticket", asset=asset, summary=summary)
                st.success(f"Brouillon enregistré : {draft['id']}")
        st.subheader("Validation humaine")
        for draft in maintenance.pending(asset):
            with st.form(draft["id"], clear_on_submit=True):
                st.caption(f"{draft['asset']} · {draft['created']} UTC · {draft['id']}")
                st.text(draft["summary"])
                key = st.text_input("Clé du valideur", type="password", key=f"key-{draft['id']}")
                if st.form_submit_button("Valider et créer le ticket"):
                    try:
                        st.success(f"Ticket créé : {maintenance.approve(draft['id'], key)}")
                    except (PermissionError, ValueError) as exc:
                        st.error(str(exc))
        tickets = maintenance.issued(asset)
        if tickets:
            st.subheader("Tickets créés")
            st.table(tickets)
    else:
        st.info("Saisissez l’identifiant de l’équipement dans la barre latérale.")
