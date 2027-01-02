# MaintiDoc - RAG Agentique Multimodal

MaintiDoc interroge des PDF avec LlamaIndex, PGVector, CLIP et Ollama. Un adaptateur expérimental permet aussi de rechercher des passages de maintenance en anglais à partir de questions en français.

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
.\.venv\Scripts\python -m streamlit run app.py
```

L'application ouvre automatiquement l'interface sur `http://localhost:8501`.

## Utilisation

1. Dans l'onglet **Document**, charger un PDF ou utiliser le PDF *Attention is all you need* fourni.
2. Cliquer sur **Extraire, décrire et indexer** si le PDF n’a pas encore été indexé. Le PDF fourni peut être réutilisé directement si son index existe déjà.
3. Dans **Question**, saisir une question.
4. Choisir **Agent LangChain** ou **RAG direct**.
5. Choisir la langue de réponse (français par défaut), puis cliquer sur **Poser la question**.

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

## Validation de la première partie

Le [sujet du professeur](Activite_RAG_Multimodal_Agentique.pdf) demande du code documenté, une base PGVector alimentée, une interface avec démonstration et une note technique. Les sections Architecture et Note technique décrivent le traitement. Pour la démonstration métier, utiliser le [manuel fictif POMPE-DEMO](demo/manuel-pompe-demo.pdf) et son [pupitre illustré](demo/pupitre-demo.png).

| PDF vérifié dans PostgreSQL | Passages | Tableaux | Images CLIP | Légendes indexées |
|---|---:|---:|---:|---:|
| Attention Is All You Need | 25 | 3 | 3 | 3 |
| Manuel POMPE-DEMO | 1 | 1 | 1 | 1 |

Depuis la racine, après indexation du manuel et démarrage d’Ollama, `python -m demo.verify_workflow` exécute le scénario du voyant avec les modèles locaux et la base PGVector. Le script crée un historique de test temporaire et vérifie que l’agent retrouve la page du manuel, consulte les deux interventions et laisse un brouillon en attente. Les tests de `tests/test_web.py` couvrent ensuite le geste de validation dans Streamlit.

Le parcours a été exécuté depuis les contrôles Streamlit avec le PDF fourni, PostgreSQL/PGVector et le mode **Agent LangChain**. La réindexation a produit 25 passages, 3 tableaux, 3 images et 3 légendes.

| Question de démonstration | Résultat observé |
|---|---|
| Quels scores BLEU le tableau 2 donne-t-il pour les modèles Transformer base et big en anglais-allemand et anglais-français ? | La réponse donne 27,3 et 38,1 pour le modèle de base, puis 28,4 et 41,0 pour le grand modèle. Le tableau retrouvé porte le nom du PDF et le numéro de page 8. |
| Retrouve et affiche la figure 1 de l’architecture du Transformer. Sur quelle page se trouve ce schéma ? | La réponse cite la page 3. L’interface affiche en premier le schéma dont la légende imprimée est « Figure 1: The Transformer - model architecture. ». |

Lors du test en mode **Agent LangChain**, les deux réponses ont été rédigées en français et ont cité le fichier `attention is all you need.pdf`, pages 8 et 3 respectivement. Le panneau **Sources retrouvées** permet de consulter le tableau ou le schéma correspondant.

Pour un PDF déjà indexé avant l’ajout des légendes imprimées, cliquer une fois sur **Extraire, décrire et indexer**. Lorsqu’une figure est demandée par numéro, les images associées à ce numéro passent en tête. En l’absence de légende numérotée reconnue sous l’image, la recherche utilise la similarité CLIP.

## Étape 2 — Fine-tuning de la recherche documentaire

[Ouvrir le notebook d’entraînement dans Google Colab](https://colab.research.google.com/github/Lina7766/project_IA_Generative/blob/main/finetuning/MaintiDoc_Colab.ipynb). Choisir **Exécution → Tout exécuter** pour entraîner sur CPU, évaluer puis télécharger les poids et les métriques de cette session.

Dans la barre latérale de Streamlit, **Recherche maintenance FR → EN (LoRA)** active l’adaptateur pour les requêtes textuelles en mode agent ou RAG direct. Les passages sont encodés avec le MiniLM de base, ce qui permet de comparer les deux modes sur le même index PGVector. Qwen assure ensuite la génération à partir des passages retrouvés.

L’expérience utilise 24 extraits synthétiques en anglais et deux questions françaises par extrait. L’entraînement utilise 16 extraits (32 questions). Les 8 autres extraits (16 questions) sont réservés au test. Chaque question de test doit retrouver son extrait parmi les 24 candidats. Les passages proviennent d’exemples pédagogiques rédigés pour le projet.

| Résultat sur 16 questions | MiniLM de base | MiniLM avec LoRA |
|---|---:|---:|
| Bon passage en première position | 6 | 5 |
| Bon passage parmi les trois premiers | 10 | 11 |
| Moyenne de l’inverse du rang du bon passage (MRR) | 0,5097 | 0,5229 |

Le faible effectif et le recul en première position motivent le choix de garder la recherche standard par défaut. Ces mesures portent sur le classement des passages. Une validation sur les manuels et les questions réelles des techniciens reste nécessaire pour estimer l’intérêt de l’adaptateur sur le terrain.

### Reproduire l’expérience

Depuis la racine du projet, avec les dépendances de `requirements.txt` installées, évaluer les poids livrés avec la commande suivante.

```powershell
python -m finetuning.train --evaluate-only
```

Pour répéter l’entraînement dans un dossier séparé et évaluer le nouvel adaptateur, exécuter les commandes suivantes.

```powershell
python -m finetuning.train --output data/essai_lora
python -m finetuning.train --output data/essai_lora --evaluate-only
```

L’entraînement sur CPU ajuste 36 864 paramètres LoRA de rang 4 sur les projections de requêtes et de valeurs des six couches d’attention de MiniLM. Il utilise dix époques, des lots de huit questions, AdamW (taux de 0,001) et une graine de 42. Pour chaque question, la perte d’entropie croisée compare les similarités cosinus aux 16 passages d’entraînement, avec une température de 0,07. La révision de MiniLM est fixée dans `src/query_adapter.py`. La première exécution requiert ce modèle en cache ou l’accès à Hugging Face.

Les données figurent dans `finetuning/examples.tsv`, les poids dans `finetuning/artifacts/query.safetensors` et les mesures dans `finetuning/artifacts/metrics.json`.

## Étapes 3 et 4 — Interventions, tickets et clients

Depuis la racine du dépôt sous Windows, installer les dépendances puis lancer le déploiement local.

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\start-local.ps1
```

Le client Web écoute sur `http://127.0.0.1:8502`. Le lanceur démarre PGVector et initialise un historique fictif pour **POMPE-DEMO**. Pour traiter les photos, installer le modèle avec `ollama pull qwen3-vl:2b-instruct`. La variable `MAINTIDOC_VISION_MODEL` permet de sélectionner un autre modèle visuel déjà installé dans Ollama.

1. Dans **Document**, sélectionner **Utiliser le manuel POMPE-DEMO**, puis indexer le manuel si nécessaire. Dans **Question**, choisir **Manuel + historique + brouillon** et joindre `demo/pupitre-demo.png` (illustration synthétique) ou une photo JPEG/PNG de l’équipement documenté. Exemple de question : « Que signifie V2 orange ? Consulte les dernières interventions et prépare un brouillon pour consigner cette observation. » La référence attendue pour V2 est le tableau 1 du manuel fictif, page 1.
2. Ouvrir **Interventions et tickets** pour lire les entrées datées ou préparer directement un brouillon. Les deux outils MCP communiquent par entrée/sortie standard. L’agent reçoit uniquement l’identifiant de l’équipement choisi par le technicien.
3. Le valideur relit le brouillon dans le client Web, saisit sa clé et clique sur **Valider et créer le ticket**. Le ticket et sa date de validation sont enregistrés dans SQLite. Un deuxième envoi de la même validation restitue le même numéro.

Les données opérationnelles se trouvent dans `data/maintenance/workorders.sqlite3`. Les interventions réelles peuvent être importées dans la table `interventions(id, asset, date, summary)` avec un identifiant unique, un équipement en majuscules et une date ISO. La clé locale du valideur est générée une seule fois dans `data/maintenance/approval-key.txt`. Réserver son accès au valideur via les permissions du compte système. La base et la clé sont exclues de Git. Le déploiement est prévu pour un poste mono-utilisateur de confiance.

### Discord

Configurer une application Discord avec un bot sur le serveur souhaité (scopes `bot` et `applications.commands`). Dans l’environnement du processus, renseigner `DISCORD_BOT_TOKEN`, `DISCORD_GUILD_ID` et `DISCORD_USER_IDS` (identifiants numériques des techniciens séparés par des virgules). `MAINTIDOC_DOCUMENT` désigne le nom exact du PDF indexé et partagé avec ces techniciens.

```powershell
.\.venv\Scripts\python -m src.discord_bot
```

Les commandes **/question**, **/historique** et **/brouillon** répondent de manière éphémère. La validation des tickets s’effectue dans le client Web local. Pour vérifier le parcours MCP et les contrôles Discord en environnement isolé :

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

## Sécurité

- Le serveur MCP expose la consultation de l’historique et la préparation du brouillon. La création du ticket requiert la clé du valideur et une action explicite.
- La génération doit rester limitée aux sources retrouvées.
- Aucun équipement n'est piloté.

### Démonstration Discord sur POMPE-DEMO

La commande `/question` retrouve la signification du voyant V2 orange et cite le tableau 1, page 1 du manuel de démonstration.

![Réponse de MaintiDoc sur le voyant V2](<img width="405" height="231" alt="Screenshot 2027-01-02 040111" src="https://github.com/user-attachments/assets/83ef85f2-4333-4cef-9c19-72ce1dfb2630" />


La commande `/brouillon` renvoie un identifiant et laisse le brouillon en attente de validation humaine dans MaintiDoc.

![Confirmation du brouillon de maintenance]<img width="395" height="58" alt="Screenshot 2027-01-02 040703" src="https://github.com/user-attachments/assets/a5a1682c-624b-4cd2-abe0-00cbec1c43cd" />

