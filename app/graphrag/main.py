"""CLI do GraphRAG multi-agente.

  python -m graphrag.main ingest              # popula Qdrant + Neo4j
  python -m graphrag.main ask "sua pergunta"  # roda o pipeline multi-agente
  python -m graphrag.main eval                # avaliação no golden set
  python -m graphrag.main graph               # estatísticas do grafo
"""
from __future__ import annotations

import sys


def _cmd_ingest():
    from graphrag import ingest
    ingest.ingest()


def _cmd_ask(question: str):
    from graphrag import agents
    res = agents.answer(question)
    print("\n=== TRACE (agentes) ===")
    for step in res["trace"]:
        print("  •", step)
    print("\n=== FATOS DO GRAFO (multi-hop) ===")
    for f in res["facts"][:12]:
        print("  ", f)
    print("\n=== RESPOSTA ===")
    print(res["answer"])
    print(f"\n[verificado pelo fact-checker: {res['verified']}]")


def _cmd_eval():
    from graphrag import evaluate
    evaluate.run()


def _cmd_graph():
    from graphrag import stores
    driver = stores.neo4j_driver()
    with driver.session() as s:
        ents = s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        rels = s.run("MATCH ()-[r:REL]->() RETURN count(r) AS c").single()["c"]
        print(f"entidades: {ents} | relações: {rels}\n")
        print("Relações:")
        for r in s.run(
            "MATCH (a:Entity)-[r:REL]->(b:Entity) "
            "RETURN a.name AS s, r.predicate AS p, b.name AS o ORDER BY s"
        ):
            print(f"  {r['s']} -[{r['p']}]-> {r['o']}")
    driver.close()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "ingest":
        _cmd_ingest()
    elif cmd == "ask":
        if len(sys.argv) < 3:
            print('uso: ask "sua pergunta"')
            return
        _cmd_ask(" ".join(sys.argv[2:]))
    elif cmd == "eval":
        _cmd_eval()
    elif cmd == "graph":
        _cmd_graph()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
