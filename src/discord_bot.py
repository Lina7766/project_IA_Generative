"""Discord slash commands for allowlisted technicians in one guild."""
import asyncio
import os

import discord
from discord import app_commands

from src.config import CAPTION_MODEL_NAME, CLIP_MODEL_NAME, PG_CONFIG, TEXT_MODEL_NAME
from src.mcp_client import call_tool
from src.model_manager import ModelManager
from src.rag_agent import MaintiDocAgent
from src.vector_store import VectorStore


def build_client(guild_id, user_ids, source):
    guild = discord.Object(id=guild_id)
    models = ModelManager(TEXT_MODEL_NAME, CLIP_MODEL_NAME, CAPTION_MODEL_NAME)
    lock = asyncio.Lock()

    class Client(discord.Client):
        async def setup_hook(self):
            await tree.sync(guild=guild)

    client = Client(intents=discord.Intents.none())
    tree = app_commands.CommandTree(client)
    client.tree = tree

    async def authorized(interaction):
        if interaction.guild_id != guild_id or interaction.user.id not in user_ids:
            await interaction.response.send_message("Accès refusé.", ephemeral=True)
            return False
        await interaction.response.defer(ephemeral=True, thinking=True)
        return True

    @tree.command(guild=guild, name="historique", description="Dernières interventions sur un équipement")
    async def historique(interaction: discord.Interaction, equipement: str):
        if await authorized(interaction):
            rows = await call_tool("intervention_history", asset=equipement)
            message = "\n".join(f"{r['id']} · {r['date']} · {r['summary']}" for r in rows)
            await interaction.followup.send(message[:1950] or "Aucune intervention.", ephemeral=True)

    @tree.command(guild=guild, name="brouillon", description="Préparer un ticket pour validation humaine")
    async def brouillon(interaction: discord.Interaction, equipement: str, resume: str):
        if await authorized(interaction):
            draft = await call_tool("prepare_ticket", asset=equipement, summary=resume)
            await interaction.followup.send(f"Brouillon {draft['id']} en attente dans MaintiDoc.", ephemeral=True)

    def answer(question, asset):
        store = VectorStore(PG_CONFIG)
        if not store.connect() or not store.has_document(source):
            return "Document indisponible. Vérifiez son indexation dans PostgreSQL."
        agent = MaintiDocAgent(store, models, source, "français")
        response, _ = agent.ask_langchain(question, asset)
        return response

    @tree.command(guild=guild, name="question", description="Interroger le manuel indexé")
    async def question(interaction: discord.Interaction, equipement: str, demande: str):
        if await authorized(interaction):
            async with lock:
                response = await asyncio.to_thread(answer, demande, equipement)
            await interaction.followup.send(response[:1950], ephemeral=True, allowed_mentions=discord.AllowedMentions.none())

    @tree.error
    async def on_error(interaction, error):
        if interaction.response.is_done():
            await interaction.followup.send("La demande a échoué. Vérifiez le service local.", ephemeral=True)
        else:
            await interaction.response.send_message("Demande indisponible.", ephemeral=True)

    return client


if __name__ == "__main__":
    bot = build_client(int(os.environ["DISCORD_GUILD_ID"]),
                       {int(s) for s in os.environ["DISCORD_USER_IDS"].split(",")},
                       os.environ.get("MAINTIDOC_DOCUMENT", "attention is all you need.pdf"))
    bot.run(os.environ["DISCORD_BOT_TOKEN"])
