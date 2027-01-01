from mcp.server.fastmcp import FastMCP

from src import maintenance

server = FastMCP("MaintiDoc")


@server.tool()
def intervention_history(asset: str) -> list[dict]:
    """Return the ten most recent recorded interventions for an asset."""
    return maintenance.history(asset)


@server.tool()
def prepare_ticket(asset: str, summary: str) -> dict:
    """Save a maintenance draft for human review."""
    return maintenance.prepare(asset, summary)


if __name__ == "__main__":
    server.run(transport="stdio")
