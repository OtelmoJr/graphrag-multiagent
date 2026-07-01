"""Conexões com Neo4j (grafo) e Qdrant (vetores)."""
from __future__ import annotations

from neo4j import GraphDatabase
from qdrant_client import QdrantClient

from graphrag import config


def neo4j_driver():
    return GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )


def qdrant_client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL)
