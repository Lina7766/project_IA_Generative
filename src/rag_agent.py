from __future__ import annotations

import json
import re
import urllib.request

from src.config import OLLAMA_HOST, OLLAMA_MODEL


def figure_number(question: str) -> str | None:
    match = re.search(r"\bfig(?:ure|\.)?\s*(\d+(?:\.\d+)*)\b", question, re.I)
    return match.group(1) if match else None


class MaintiDocAgent:
    def __init__(self, store, models, source: str | None = None, answer_language: str | None = None,
                 adapted_search: bool = False):
        self.store = store
        self.models = models
        self.source = source
        self.answer_language = answer_language
        self.adapted_search = adapted_search

    def _answer_instructions(self) -> str:
        language = f"en {self.answer_language}" if self.answer_language else "dans la langue de la question"
        return (
            f"Rédige toute la réponse finale {language}, même si les extraits sont en anglais. "
            "Pour chaque affirmation documentaire, recopie la référence exacte fournie "
            "avec l’extrait, y compris le nom complet du fichier et la page. "
        )

    def _resolve_citations(self, answer: str, retrieved: dict) -> str:
        # Only expand a placeholder when its page identifies one retrieved document.
        def expand(match):
            page = int(match.group(1))
            files = {item["source"] for items in retrieved.values() for item in items if item["page"] == page}
            if len(files) == 1:
                return f"[{next(iter(files))}, page {page}]"
            return match.group()

        return re.sub(r"\[\s*source\s*,\s*(?:page|p\.)\s*(\d+)\s*\]", expand, answer, flags=re.I)

    def retrieve(self, question: str, k: int = 6) -> dict[str, list[dict]]:
        text_vector = self.models.embed_query(question, self.adapted_search)
        visual_vector = self.models.embed_visual_text(question)
        text_results = self.store.search_text(text_vector, k=k, source=self.source)
        image_results = self.store.search_images(visual_vector, k=4, source=self.source, figure_number=figure_number(question))
        return {"text": text_results, "images": image_results}

    def ask(self, question: str) -> tuple[str, dict[str, list[dict]]]:
        retrieved = self.retrieve(question)
        context_parts = []
        for item in retrieved["text"]:
            context_parts.append(
                f"[{item['source']}, page {item['page']}] ({item['kind']})\n"
                f"{item['content']}"
            )
        for item in retrieved["images"]:
            context_parts.append(
                f"[{item['source']}, page {item['page']}] (image)\n"
                f"Description: {item.get('description', item.get('content', ''))}\n"
                f"Chemin: {item['image_path']}"
            )
        context = "\n\n".join(context_parts) if context_parts else "Aucun document pertinent trouvé."

        system_prompt = (
            "Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance. "
            "Réponds uniquement à partir du contexte fourni. Si une information manque, dis-le clairement. "
            f"{self._answer_instructions()}"
            "Ne pilote aucun équipement et ne remplace pas un technicien habilité."
        )
        user_prompt = f"Contexte:\n{context}\n\nQuestion:\n{question}"

        answer = self._generate(system_prompt, user_prompt)
        return self._resolve_citations(answer, retrieved), retrieved

    def review_observation(self, question: str, asset: str):
        """Run the three requested actions in order after explicit operator selection."""
        from langchain_ollama import ChatOllama
        from src.mcp_client import call

        vector = self.models.embed_query(question, self.adapted_search)
        pages = self.store.search_text(vector, k=3, source=self.source)
        records = call("intervention_history", asset=asset)
        evidence = {"text": pages, "images": [], "history": records, "drafts": []}
        if not pages:
            return "Aucun passage du manuel retrouvé. Vérifiez le document sélectionné.", evidence
        context = "\n".join(f"[{p['source']}, page {p['page']}] {p['content']}" for p in pages)
        llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_HOST, temperature=0, num_predict=250)
        answer = llm.invoke([
            ("system", self._answer_instructions() + "Résume en trois phrases l’observation, sa signification "
             "documentée et l’historique. Distingue le voyant d’un diagnostic. Cite les interventions par ID."),
            ("human", f"Demande : {question}\nManuel : {context}\nInterventions : {json.dumps(records, ensure_ascii=False)}"),
        ]).text.strip()
        if not answer:
            raise ValueError("Synthèse vide. Relancer la demande.")
        answer = self._resolve_citations(answer, {"text": pages})
        draft = call("prepare_ticket", asset=asset, summary=answer)
        evidence["drafts"].append(draft)
        return answer, evidence

    def ask_langchain(self, question: str, asset: str = "") -> tuple[str, dict[str, list[dict]]]:
        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langchain_ollama import ChatOllama

        sources = {"text": {}, "images": {}}

        @tool
        def search_document(query: str) -> str:
            """Recherche des passages, tableaux et descriptions d'images dans le PDF."""
            vector = self.models.embed_query(query, self.adapted_search)
            results = self.store.search_text(vector, k=3, source=self.source)
            sources["text"].update((item["chunk_id"], item) for item in results)
            return "\n\n".join(
                f"[{item['source']}, page {item['page']}] ({item['kind']}) {item['content']}"
                for item in results
            ) or "Aucun passage trouvé."

        @tool
        def search_images(query: str) -> str:
            """Recherche des images et schémas dans le PDF avec CLIP."""
            vector = self.models.embed_visual_text(query)
            results = self.store.search_images(vector, k=4, source=self.source, figure_number=figure_number(question))
            sources["images"].update((item["chunk_id"], item) for item in results)
            return "\n".join(
                f"[{item['source']}, page {item['page']}] {item.get('description', '')}"
                for item in results
            ) or "Aucune image trouvée."

        tools = [search_document, search_images]
        if asset.strip():
            from src.mcp_client import call

            @tool
            def intervention_history() -> str:
                """Consulter les dernières interventions sur l’équipement sélectionné."""
                records = call("intervention_history", asset=asset)
                sources.setdefault("history", {}).update((r["id"], r) for r in records)
                return json.dumps(records, ensure_ascii=False)

            @tool
            def prepare_ticket(summary: str) -> str:
                """Enregistrer un brouillon pour validation humaine si la demande le justifie."""
                drafts = sources.setdefault("drafts", {})
                if not drafts:
                    draft = call("prepare_ticket", asset=asset, summary=summary)
                    drafts[draft["id"]] = draft
                return json.dumps(list(drafts.values()), ensure_ascii=False)

            tools.extend([intervention_history, prepare_ticket])

        llm = ChatOllama(
            model=OLLAMA_MODEL, base_url=OLLAMA_HOST, temperature=0.1, num_predict=320,
        )
        query_instruction = (
            "Pour search_document, formule la recherche dans la langue de la question."
            if self.adapted_search else "Recherche en anglais si le PDF est en anglais."
        )
        agent = create_agent(
            llm,
            tools=tools,
            system_prompt=(
                "Tu es MaintiDoc. Appelle au moins un outil de recherche avant de répondre. "
                f"{query_instruction} Réponds brièvement à partir des résultats. "
                f"{self._answer_instructions()}"
                "Si les sources ne suffisent pas, dis-le clairement."
                " Cite les interventions par leur identifiant. Un brouillon attend une validation humaine."
            ),
        )
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": 12},
        )
        retrieved = {kind: list(items.values()) for kind, items in sources.items()}
        if not any(retrieved.values()):
            return "Aucune source pertinente n’a été retrouvée.", retrieved
        documents = {k: retrieved[k] for k in ("text", "images")}
        return self._resolve_citations(result["messages"][-1].text, documents), retrieved

    def _generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps({
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{OLLAMA_HOST.rstrip('/')}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
            return result["message"]["content"]
        except Exception as exc:
            return (
                "Je n'ai pas pu joindre Ollama. Vérifiez qu'Ollama tourne et que le modèle "
                f"`{OLLAMA_MODEL}` est installé.\n\n"
                f"Détail technique: {type(exc).__name__}: {exc}"
            )
