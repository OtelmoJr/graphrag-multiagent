"""Retrieval híbrido: busca vetorial (Qdrant) + expansão no grafo (Neo4j).

É a expansão no grafo que dá o poder multi-hop: a partir das entidades citadas na
pergunta, percorre relações a vários saltos e traz fatos conectados que a busca
vetorial pura não recuperaria.
"""
from __future__ import annotations

from graphrag import config, llm, stores


def _entity_names(session) -> list[str]:
    return [r["name"] for r in session.run("MATCH (n:Entity) RETURN n.name AS name")]


def _seeds(question: str, names: list[str]) -> list[str]:
    ql = question.lower()
    # entidades cujo nome aparece na pergunta (match mais longo primeiro)
    return sorted([n for n in names if n.lower() in ql], key=len, reverse=True)


def hybrid_retrieve(question: str, k: int = 4, hops: int = 3) -> dict:
    # 1) vetorial
    qvec = llm.embed([question])[0]
    qc = stores.qdrant_client()
    hits = qc.query_points(collection_name=config.COLLECTION, query=qvec, limit=k).points
    chunks = [
        {"doc": h.payload["doc"], "text": h.payload["text"], "score": round(h.score, 3)}
        for h in hits
    ]

    # 2) grafo (multi-hop a partir das entidades da pergunta)
    facts, seeds = [], []
    driver = stores.neo4j_driver()
    with driver.session() as s:
        seeds = _seeds(question, _entity_names(s))
        if seeds:
            rows = s.run(
                f"""
                MATCH (n:Entity)-[rels:REL*1..{int(hops)}]-(m:Entity)
                WHERE n.name IN $seeds
                UNWIND rels AS rel
                RETURN DISTINCT startNode(rel).name AS s, rel.predicate AS p,
                       endNode(rel).name AS o
                LIMIT 80
                """,
                seeds=seeds,
            )
            facts = [f'{r["s"]} -[{r["p"]}]-> {r["o"]}' for r in rows]
    driver.close()
    return {"chunks": chunks, "facts": facts, "seeds": seeds}


def format_context(retr: dict) -> str:
    chunks = "\n".join(f'- ({c["doc"]}) {c["text"]}' for c in retr["chunks"]) or "(nenhum)"
    facts = "\n".join(f"- {f}" for f in retr["facts"]) or "(nenhum)"
    return f"TRECHOS:\n{chunks}\n\nFATOS DO GRAFO:\n{facts}"
