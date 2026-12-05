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
docker compose up -d --wait
```

Installer et démarrer le modèle:

```powershell
ollama pull qwen2.5:latest
```

Ouvrir Ollama Desktop ou lancer `ollama serve` si le service n’est pas déjà actif. PostgreSQL est accessible depuis Windows sur `127.0.0.1:55432`.

Lancer l'application:

```powershell
streamlit run app.py
```

L'application ouvre automatiquement l'interface sur `http://localhost:8501`.

## Utilisation

1. Dans l'onglet **Document**, charger un PDF ou utiliser le PDF *Attention is all you need* fourni.
2. Cliquer sur **Extraire, décrire et indexer** si le PDF n’a pas encore été indexé. Le PDF fourni peut être réutilisé directement si son index existe déjà.
3. Dans **Question**, saisir une question.
4. Choisir **Agent LangChain** ou **RAG direct**.

## Architecture

- `PDFProcessor` utilise PyMuPDF pour lire le PDF et représente les pages, tableaux et images dans LlamaIndex. LlamaIndex segmente le texte en passages.
- `ModelManager`: Sentence Transformers pour le texte, CLIP pour les images, BLIP pour les légendes.
- `VectorStore` stocke les passages, les tableaux et les légendes vectorisées dans `maintidoc_chunks`. Il stocke les vecteurs CLIP et les descriptions dans `maintidoc_images`. Les entrées conservent le PDF et le numéro de page.
- `MaintiDocAgent` utilise Qwen 2.5 7B via Ollama et LangChain pour sélectionner les outils de recherche. L’interface affiche les sources renvoyées par les outils appelés.
- `app.py`: interface Streamlit.

## Fonctionnement de secours

Si PostgreSQL est indisponible, l’application utilise un index local dans `data/fallback_index.npz`. Pour la démonstration de la Partie I, vérifier que la barre latérale affiche **postgres** avant d’indexer le PDF.

## Note technique

- **all-MiniLM-L6-v2** produit des vecteurs de dimension 384 pour les passages, les tableaux et les légendes. **CLIP ViT-B/32** produit des vecteurs de dimension 512 pour la recherche d’images. **BLIP** génère les légendes. **Qwen 2.5 7B** est exécuté localement par Ollama.
- Les modèles d’indexation doivent être téléchargés au premier usage. La détection des tableaux dépend de leur mise en page et l’extraction d’images couvre les images intégrées. Les PDF scannés exigent une étape d’OCR. Les légendes automatiques peuvent omettre des détails, notamment les libellés des schémas.
- « What mechanism does the Transformer rely on instead of recurrence? » Réponse de référence dans le résumé, page 1. Le Transformer repose sur des mécanismes d’attention, sans récurrence ni convolution.
- « Which BLEU scores are reported for the Transformer base and big models in Table 2? » Réponse de référence dans le tableau 2, page 8. Le modèle de base obtient 27,3 en anglais–allemand et 38,1 en anglais–français. Le grand modèle obtient 28,4 et 41,0.

## Sécurité

- Le ticket humain est hors périmètre de cette partie.
- La génération doit rester limitée aux sources retrouvées.
- Aucun équipement n'est piloté.
