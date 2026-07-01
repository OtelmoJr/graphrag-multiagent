"""Ingestão: corpus -> Qdrant (vetores) + Neo4j (grafo de conhecimento).

O grafo é extraído por LLM em modo JSON (mais confiável com modelos pequenos do
que abordagens baseadas em tool-calling).
"""
from __future__ import annotations

import os

from qdrant_client.models import Distance, PointStruct, VectorParams

from graphrag import config, llm, stores

EXTRACT_SYSTEM = (
    "Você extrai um grafo de conhecimento de um texto em português. "
    "Responda APENAS com JSON válido, sem comentários."
)
EXTRACT_PROMPT = """Extraia entidades e relações do texto.

Tipos de entidade permitidos: Person, Team, Product, Project.
Predicados de relação permitidos: LEADS, REPORTS_TO, MEMBER_OF, MAINTAINS,
BUILT_ON, CONSUMES, CONDUCTS, DEPENDS_ON, SPONSORS.

Use os nomes EXATAMENTE como aparecem no texto. Formato de saída:
{{"entities":[{{"name":"...","type":"..."}}],
  "relations":[{{"source":"...","predicate":"...","target":"..."}}]}}

Texto:
\"\"\"
{doc}
\"\"\""""


def _docs() -> dict[str, str]:
    out = {}
    for fn in sorted(os.listdir(config.CORPUS_DIR)):
        if fn.endswith(".md"):
            with open(os.path.join(config.CORPUS_DIR, fn), encoding="utf-8") as f:
                out[fn] = f.read()
    return out


def _chunks(docs: dict[str, str]) -> list[dict]:
    chunks = []
    for fn, text in docs.items():
        for para in text.split("\n\n"):
            para = para.strip()
            if len(para) >= 40:
                chunks.append({"doc": fn, "text": para})
    return chunks


def _build_vectors(chunks: list[dict]) -> None:
    vectors = llm.embed([c["text"] for c in chunks])
    dim = len(vectors[0])
    qc = stores.qdrant_client()
    qc.recreate_collection(
        config.COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=vectors[i], payload={"doc": c["doc"], "text": c["text"]})
        for i, c in enumerate(chunks)
    ]
    qc.upsert(config.COLLECTION, points=points)
    print(f"[qdrant] {len(points)} trechos indexados (dim={dim})")


def _names(value) -> list[str]:
    """Normaliza um campo do LLM (string, lista ou None) em lista de strings."""
    if isinstance(value, list):
        return [str(x).strip() for x in value if x]
    return [str(value).strip()] if value else []


def _merge_graph(session, data: dict, doc: str) -> None:
    for e in data.get("entities", []):
        if not isinstance(e, dict):
            continue
        etype = e.get("type")
        for name in _names(e.get("name")):
            session.run(
                "MERGE (n:Entity {name:$name}) SET n.type = coalesce($type, n.type)",
                name=name, type=etype,
            )
    for r in data.get("relations", []):
        if not isinstance(r, dict):
            continue
        preds = _names(r.get("predicate")) or ["RELATED"]
        for s in _names(r.get("source")):
            for t in _names(r.get("target")):
                for p in preds:
                    session.run(
                        """
                        MERGE (a:Entity {name:$s})
                        MERGE (b:Entity {name:$t})
                        MERGE (a)-[rel:REL {predicate:$p}]->(b)
                        SET rel.source = $doc
                        """,
                        s=s, t=t, p=p, doc=doc,
                    )


def _build_graph(docs: dict[str, str]) -> None:
    driver = stores.neo4j_driver()
    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        for fn, text in docs.items():
            data = llm.complete_json(
                EXTRACT_PROMPT.format(doc=text), system=EXTRACT_SYSTEM
            )
            n_e = len(data.get("entities", []))
            n_r = len(data.get("relations", []))
            _merge_graph(s, data, fn)
            print(f"[neo4j] {fn}: {n_e} entidades, {n_r} relações")
        stats = s.run(
            "MATCH (n:Entity) WITH count(n) AS ents "
            "MATCH ()-[r:REL]->() RETURN ents, count(r) AS rels"
        ).single()
        print(f"[neo4j] total: {stats['ents']} entidades, {stats['rels']} relações")
    driver.close()


def ingest() -> None:
    docs = _docs()
    chunks = _chunks(docs)
    print(f"[corpus] {len(docs)} documentos, {len(chunks)} trechos")
    _build_vectors(chunks)
    _build_graph(docs)
    print("[ok] ingestão concluída")


if __name__ == "__main__":
    ingest()
