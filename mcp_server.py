"""MCP server exposing the project's tools.  python mcp_server.py (stdio)"""
from mcp.server.mcpserver import MCPServer
import agents
mcp=MCPServer("predictive-maintenance")

@mcp.tool()
def predict_rul(engine_id: int) -> dict:
    """Predicted remaining useful life and lower bound for test engine 1-100."""
    return agents.load(100)[engine_id-1] | {"true": None}

@mcp.tool()
def diagnose_engine(engine_id: int) -> dict:
    """Urgency, fault and component from the ontology."""
    return agents.diagnose(predict_rul(engine_id))

@mcp.tool()
def retrieve_docs(query: str) -> list:
    """Top 5 knowledge base chunks (BM25)."""
    return agents.retrieve(query)

@mcp.tool()
def plan_maintenance(technicians: int = 3, blade_sets: int = 4, budget: int = 200) -> dict:
    """Schedule the 20-engine fleet for the next 30 days."""
    out=agents.run(agents.load(), {"technicians":technicians,"blade_sets":blade_sets,"budget":budget})
    return {"plan":out["plan"],"unscheduled":out["missed"]}

if __name__=="__main__": mcp.run()
