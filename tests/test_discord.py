import unittest
from unittest.mock import AsyncMock, Mock, patch

import discord
from src.discord_bot import build_client


class DiscordAccess(unittest.IsolatedAsyncioTestCase):
    async def test_access_and_private_response(self):
        bot = build_client(123, {45}, "demo.pdf")
        guild = discord.Object(id=123)
        self.assertEqual({c.name for c in bot.tree.get_commands(guild=guild)},
                         {"historique", "question", "brouillon"})
        command = bot.tree.get_command("historique", guild=guild)
        interaction = Mock(guild_id=123, response=AsyncMock(), followup=AsyncMock())
        with patch("src.discord_bot.call_tool", new_callable=AsyncMock, return_value=[]) as mcp:
            interaction.user.id = 46
            await command.callback(interaction, "POMPE-DEMO")
            mcp.assert_not_awaited()
            interaction.response.send_message.assert_awaited_once_with("Accès refusé.", ephemeral=True)
            interaction.user.id = 45
            await command.callback(interaction, "POMPE-DEMO")
            mcp.assert_awaited_once_with("intervention_history", asset="POMPE-DEMO")
            interaction.followup.send.assert_awaited_once_with("Aucune intervention.", ephemeral=True)
        await bot.close()
