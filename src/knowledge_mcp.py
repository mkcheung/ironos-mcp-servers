import os

import psycopg2
from fastmcp import FastMCP
from pgvector.psycopg2 import register_vector
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://ironos:ironos@db:5432/ironos")

_model = SentenceTransformer("all-MiniLM-L6-v2")


class KnowledgeChunk(BaseModel):
    chunk_text: str
    source: str
    topic: str
    metadata: dict


def _get_conn():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


mcp = FastMCP(name="knowledge-mcp", version="1.0.0")


@mcp.tool()
def search_fitness_knowledge(query: str, k: int = 5) -> list[KnowledgeChunk]:
    """Search the fitness knowledge base by semantic similarity."""
    embedding = _model.encode(query)
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_text, source, topic, metadata
                FROM fitness_knowledge
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (embedding, k),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    return [
        KnowledgeChunk(chunk_text=r[0], source=r[1], topic=r[2], metadata=r[3] or {})
        for r in rows
    ]


@mcp.tool()
def get_topic(topic: str) -> list[KnowledgeChunk]:
    """Return all knowledge chunks for an exact topic match, ordered by id."""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_text, source, topic, metadata
                FROM fitness_knowledge
                WHERE topic = %s
                ORDER BY id
                """,
                (topic,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    return [
        KnowledgeChunk(chunk_text=r[0], source=r[1], topic=r[2], metadata=r[3] or {})
        for r in rows
    ]


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8003)
