# ironos-mcp-servers

FastMCP 3.x MCP servers for IronOS fitness coaching platform.

Servers planned:
- Training Log MCP (user workout data)
- Fitness Knowledge MCP (RAG over fitness corpus)
- Wger MCP (exercise database)

## Quick start

```bash
pip install -r requirements.txt
uvicorn src.placeholder:app --reload --port 8001
```
