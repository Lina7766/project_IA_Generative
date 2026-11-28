# MaintiDoc - RAG Agentique Multimodal

Première partie du projet: extraction, indexation, recherche texte/image et génération avec LlamaIndex, PGVector, CLIP et Ollama.

## Prérequis

- Windows avec Python 3.11 ou 3.12
- Docker Desktop
- Ollama

## Installation

```powershell
cd C:\Users\linam\Desktop\projet_IA_Generative
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Lancer PostgreSQL avec PGVector:

```powershell
docker compose up -d
```

Installer et démarrer le modèle:

```powershell
ollama pull qwen2.5:7b
ollama serve
```

Lancer l'application:

```powershell
streamlit run app.py
```

L'application ouvre automatiquement l'interface sur `http://localhost:8501`.

## Utilisation

1. Dans l'onglet **Document**, charger un PDF ou utiliser le PDF *Attention is all you need* fourni.
2. Cliquer sur **Extraire, décrire et indexer**.
3. Dans **Question**, saisir une question.
4. Choisir **Agent LangChain** ou **RAG direct**.

## Architecture

- `PDFProcessor`: texte, tableaux et images via PyMuPDF/PDFPlumber et LlamaIndex nodes.
- `ModelManager`: Sentence Transformers pour le texte, CLIP pour les images, BLIP pour les légendes.
- `VectorStore`: tables PGVector séparées pour textes/tableaux et images. Un stockage local de secours est créé si PostgreSQL est indisponible.
- `MaintiDocAgent`: récupération hybride texte/image, génération Ollama/Qwen et outils LangChain.
- `app.py`: interface Streamlit.

## Fonctionnement de secours

Si Docker ou PostgreSQL est indisponible, l'application utilise `data/fallback_index.pickle` dans ce dossier. Il est possible d'utiliser l'application sans PGVector, mais la persistance et les performances PostgreSQL ne sont alors pas utilisées.

## Sécurité

- Le ticket humain est hors périmètre de cette partie.
- La génération doit rester limitée aux sources retrouvées.
- Aucun équipement n'est piloté.
