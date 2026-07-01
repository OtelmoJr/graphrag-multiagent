"""Avaliação estilo Ragas (LLM-as-judge), 100% local.

Para cada pergunta do golden set: roda o pipeline multi-agente, checa o acerto
factual (a resposta contém o fato esperado?) e a faithfulness (a resposta é
sustentada pelo contexto recuperado?).
"""
from __future__ import annotations

from graphrag import agents, llm

GOLD = [
    {
        "q": "Quem lidera a equipe que mantém o produto sobre o qual o Recomendador Aurora é construído?",
        "must": ["Bruno Alves"],
    },
    {"q": "A quem Carla Dias se reporta?", "must": ["Ana Ribeiro"]},
    {
        "q": "Quais produtos seriam afetados por uma indisponibilidade do Lakehouse Aurora?",
        "must": ["Recomendador", "Painel"],
    },
]

JUDGE_SYSTEM = "Você é um avaliador rigoroso. Responda apenas JSON."


def _faithfulness(question: str, context: str, answer: str) -> bool:
    prompt = (
        f"Pergunta: {question}\n\nContexto:\n{context}\n\nResposta:\n{answer}\n\n"
        'A resposta é inteiramente sustentada pelo contexto? '
        'Responda JSON: {"faithful": true|false}'
    )
    return bool(llm.complete_json(prompt, system=JUDGE_SYSTEM).get("faithful"))


def run() -> None:
    hits = faithfuls = 0
    for i, item in enumerate(GOLD, 1):
        res = agents.answer(item["q"])
        ans = res["answer"]
        hit = all(m.lower() in ans.lower() for m in item["must"])
        # reconstrói o contexto usado para julgar faithfulness
        from graphrag import retrieval
        ctx = retrieval.format_context(retrieval.hybrid_retrieve(item["q"]))
        faithful = _faithfulness(item["q"], ctx, ans)
        hits += hit
        faithfuls += faithful
        print(f"\n[{i}] {item['q']}")
        print(f"    resposta: {ans[:200].strip()}")
        print(f"    acerto factual: {'OK' if hit else 'FALHOU'} (esperado: {item['must']})")
        print(f"    faithfulness:   {'OK' if faithful else 'FALHOU'}")
    n = len(GOLD)
    print(f"\n=== Resumo: acerto factual {hits}/{n} | faithfulness {faithfuls}/{n} ===")


if __name__ == "__main__":
    run()
