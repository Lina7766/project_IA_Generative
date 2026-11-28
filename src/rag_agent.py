from __future__ import annotations

import json
import urllib.request

from src.config import OLLAMA_HOST, OLLAMA_MODEL


class MaintiDocAgent:
    def __init__(self, store, models):
        self.store = store
        self.models = models

    def retrieve(self, question: str, k: int = 6) -> dict[str, list[dict]]:
        text_vector = self.models.embed_text([question])[0]
        visual_vector = self.models.embed_visual_text(question)
        text_results = self.store.search_text(text_vector, k=k)
        image_results = self.store.search_images(visual_vector, k=4)
        return {"text": text_results, "images": image_results}

    def ask(self, question: str) -> tuple[str, dict[str, list[dict]]]:
        retrieved = self.retrieve(question)
        context_parts = []
        for item in retrieved["text"]:
            context_parts.append(
                f"[{item['kind'].upper()} | {item['source']} | page {item['page']}]\n"
                f"{item['content']}"
            )
        for item in retrieved["images"]:
            context_parts.append(
                f"[IMAGE | {item['source']} | page {item['page']}]\n"
                f"Description: {item.get('description', item.get('content', ''))}\n"
                f"Chemin: {item['image_path']}"
            )
        context = "\n\n".join(context_parts) if context_parts else "Aucun document pertinent trouvé."

        system_prompt = (
            "Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance. "
            "Réponds uniquement à partir du contexte fourni. Cite toujours les sources "
            "sous la forme [source, page]. Si une information manque, dis-le clairement. "
            "Ne pilote aucun équipement et ne remplace pas un technicien habilité."
        )
        user_prompt = f"Contexte:\n{context}\n\nQuestion:\n{question}"

        answer = self._generate(system_prompt, user_prompt)
        return answer, retrieved

    def ask_langchain(self, question: str) -> tuple[str, dict[str, list[dict]]]:
        try:
            from langchain.agents import AgentExecutor, create_react_agent
            from langchain_core.prompts import PromptTemplate
            from langchain_core.tools import Tool
            from langchain_community.chat_models import ChatOllama

            def search_document(query: str) -> str:
                vector = self.models.embed_text([query])[0]
                results = self.store.search_text(vector, k=6)
                return json.dumps(results, ensure_ascii=False, default=str)

            def search_images(query: str) -> str:
                vector = self.models.embed_visual_text(query)
                results = self.store.search_images(vector, k=4)
                return json.dumps(results, ensure_ascii=False, default=str)

            tools = [
                Tool(
                    name="search_document",
                    func=search_document,
                    description="Recherche du texte et des tableaux pertinents dans les documents indexés.",
                ),
                Tool(
                    name="search_images",
                    func=search_images,
                    description="Recherche les photographies, schémas ou images pertinentes dans le PDF.",
                ),
            ]
            prompt = PromptTemplate.from_template(
                """Tu es MaintiDoc. Utilise les outils pour répondre depuis les sources indexées.
Ne pilote aucun équipement et ne remplace pas un technicien habilité.

Outils disponibles:
{tools}

Format de réponse ReAct:
Question: la question de l'utilisateur
Thought: raisonnement bref
Action: nom exact de l'outil
Action Input: entrée
Observation: résultat de l'outil
... (répéter si nécessaire)
Thought: je peux répondre
Final Answer: réponse sourcée sous la forme [source, page]

Question: {input}
{agent_scratchpad}

Nom des outils: {tool_names}"""
            )
            llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_HOST, temperature=0.1)
            agent = create_react_agent(llm, tools, prompt)
            executor = AgentExecutor(agent=agent, tools=tools, max_iterations=4, handle_parsing_errors=True)
            output = executor.invoke({"input": question})
            retrieved = self.retrieve(question)
            return str(output["output"]), retrieved
        except Exception as exc:
            answer, retrieved = self.ask(question)
            return f"{answer}\n\n[Mode de secours LangChain: {type(exc).__name__}]", retrieved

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
