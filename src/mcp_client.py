import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import ROOT_DIR


async def call_tool(name, **arguments):
    env = {k: os.environ[k] for k in ("MAINTIDOC_STATE_DIR", "SYSTEMROOT", "PATH", "LOCALAPPDATA",
                                       "USERPROFILE", "TEMP", "TMP") if k in os.environ}
    server = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"],
                                  cwd=str(ROOT_DIR), env=env)
    async with asyncio.timeout(60):
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
    if result.isError:
        raise ValueError(result.content[0].text)
    if result.structuredContent is not None:
        data = result.structuredContent
        return data.get("result", data)
    values = [json.loads(item.text) for item in result.content]
    return values if name == "intervention_history" else values[0]


def call(name, **arguments):
    return asyncio.run(call_tool(name, **arguments))
