from __future__ import annotations

import sys
from importlib.util import find_spec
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
mcp_available = find_spec("mcp") is not None
mcp_help = "Redémarrez MaintiDoc avec `.\\start-local.ps1` pour utiliser l’environnement Python du projet."

st.title("Atelier de maintenance")

with st.sidebar:
    st.header(":material/handyman: MaintiDoc")
    asset = st.text_input("Équipement", value="POMPE-DEMO", max_chars=80).strip()
    manual_status = st.empty()
    st.divider()
    adapted_search = st.toggle(
        "Recherche maintenance FR → EN (LoRA)", disabled=not QUERY_ADAPTER.is_file(),
        help="Utilise l’encodeur affiné pour rechercher des passages anglais avec une question en français.",
    )
    with st.expander("Configuration technique", icon=":material/settings:"):
        st.markdown(
            f"- Base vectorielle : **{store.mode}**\n"
            "- Texte : **all-MiniLM-L6-v2**\n"
            "- Images : **CLIP**\n"
            f"- Génération : **Ollama / {OLLAMA_MODEL}**"
        )
    st.divider()
    st.caption("Aide documentaire. Toute création de ticket nécessite une validation humaine.")

upload_tab, question_tab, work_tab = st.tabs(["Bibliothèque", "Assistant technique", "Interventions et tickets"])

with upload_tab:
    st.subheader("Choisir un manuel")
    col1, col2 = st.columns([1, 1], border=True)
    with col1:
        st.markdown("#### Importer un document")
        uploaded = st.file_uploader("Manuel ou procédure au format PDF", type=["pdf"])
    with col2:
        st.markdown("#### Manuels de démonstration")
        st.image(str(ROOT / "demo" / "pupitre-demo.png"), width=270)
        use_demo = st.button("Utiliser le manuel POMPE-DEMO", icon=":material/build:", disabled=bool(uploaded))
        use_default = st.button("Utiliser “Attention is all you need.pdf”", icon=":material/article:", disabled=bool(uploaded))

    pdf_path = None
    if uploaded:
        st.session_state["use_default_pdf"] = False
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        filename = Path(uploaded.name.replace("\\", "/")).name
        if Path(filename).suffix.lower() != ".pdf" or ":" in filename or not uploaded.getvalue().startswith(b"%PDF-"):
            st.error("Fichier PDF invalide.")
            st.stop()
        pdf_path = UPLOAD_DIR / filename
        if st.session_state.get("upload_id") != uploaded.file_id:
            st.session_state.update(upload_id=uploaded.file_id, index_ready=False, selected_pdf=filename)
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
        ready = st.session_state.get("index_ready", False)
        index_status = st.empty()
        index_status.badge("Prêt à interroger" if ready else "Indexation requise", color="green" if ready else "orange")
        st.caption(pdf_path.name)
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
            index_status.badge("Prêt à interroger", color="green")
            st.session_state.pop("last_response", None)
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

manual_status.caption("Manuel actif · " + (st.session_state.get("selected_pdf", "") if st.session_state.get("index_ready") else "Aucun"))
with question_tab:
    st.subheader("Interroger le manuel")
    if not st.session_state.get("index_ready"):
        st.info("Sélectionnez un manuel dans la Bibliothèque, puis lancez son indexation.")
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
        with st.expander("Photo et langue de réponse", icon=":material/attach_file:"):
            language = st.selectbox("Langue de réponse", ["Français", "English", "Langue de la question"])
            photo = st.file_uploader("Photo du panneau (facultatif)", type=["jpg", "jpeg", "png"])
        context = (st.session_state["selected_pdf"], asset)
        if st.button("Poser la question", type="primary", icon=":material/send:", disabled=not question.strip()):
            asked = question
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
                        if not mcp_available:
                            raise ValueError(mcp_help)
                        answer, retrieved = agent.review_observation(question, asset)
                    elif mode == "Agent LangChain":
                        answer, retrieved = agent.ask_langchain(question, asset=asset if mcp_available else "")
                    else:
                        answer, retrieved = agent.ask(question)
                except (OSError, ValueError, TimeoutError) as exc:
                    st.error(f"Demande impossible : {exc}")
                    st.stop()

            st.session_state["last_response"] = (context, asked, answer, retrieved)
        saved = st.session_state.get("last_response")
        if saved and saved[0] == context:
            _, asked, answer, retrieved = saved
            st.subheader("Dernière réponse")
            st.caption(asked)
            st.markdown(answer)
            for item in retrieved.get("history", []):
                st.write(f"{item['id']} · {item['date']} · {item['summary']}")
            for draft in retrieved.get("drafts", []):
                st.info(f"Brouillon {draft['id']} disponible dans Interventions et tickets.")

            st.subheader("Vérifier les sources")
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
    if not mcp_available:
        st.warning(mcp_help)
    elif asset:
        from src.mcp_client import call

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
        pending = maintenance.pending(asset)
        st.caption(f"{len(pending)} brouillon(s) en attente")
        for draft in pending:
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
