from fastapi import FastAPI

app = FastAPI(title="IronOS MCP Servers")


@app.get("/health")
def health():
    return {"status": "ok", "message": "MCP servers placeholder"}
