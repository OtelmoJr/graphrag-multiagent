"""Sistema multi-agente com LangGraph.

Supervisor (roteamento) → Retriever → Reader → Critic/Fact-Checker.
O Critic pode devolver a tarefa ao Reader (loop de auto-correção) até um limite.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from graphrag import config, llm, retrieval


class State(TypedDict, total=False):
    question: str
    retr: dict
    context: str
    draft: str
    verified: bool
    issues: str
    attempts: int
    answer: str
    trace: list


READER_SYSTEM = (
    "Você é o agente Leitor de um sistema de perguntas e respostas corporativo. "
    "Responda em português, de forma objetiva, usando SOMENTE o contexto fornecido "
    "(trechos e fatos do grafo). Siga a cadeia de fatos do grafo até o final: "
    "quando a pergunta perguntar QUEM, responda com o NOME da pessoa — não pare no "
    "nome de uma equipe ou produto. Encadeie os fatos passo a passo até chegar à "
    "pessoa. Cite entre parênteses os documentos usados. Se o contexto não for "
    "suficiente, diga isso explicitamente."
)
CRITIC_SYSTEM = (
    "Você é o agente Verificador de fatos. Avalie se a resposta é inteiramente "
    "sustentada pelo contexto, sem informação inventada. Responda apenas JSON."
)


def supervisor(state: State) -> State:
    trace = state.get("trace", [])
    trace.append("supervisor: planejar → recuperar, ler, verificar")
    return {"trace": trace, "attempts": 0}


def retriever(state: State) -> State:
    retr = retrieval.hybrid_retrieve(state["question"])
    trace = state.get("trace", [])
    trace.append(
        f"retriever: {len(retr['chunks'])} trechos, {len(retr['facts'])} fatos, "
        f"seeds={retr['seeds']}"
    )
    return {"retr": retr, "context": retrieval.format_context(retr), "trace": trace}


def reader(state: State) -> State:
    revise = state.get("issues")
    extra = f"\n\nUma verificação anterior apontou: {revise}\nCorrija a resposta." if revise else ""
    prompt = (
        f"Pergunta: {state['question']}\n\n{state['context']}{extra}\n\nResposta:"
    )
    draft = llm.complete(prompt, system=READER_SYSTEM)
    trace = state.get("trace", [])
    trace.append(f"reader: rascunho gerado ({len(draft)} chars)"
                 + (" [revisão]" if revise else ""))
    return {"draft": draft, "attempts": state.get("attempts", 0) + 1, "trace": trace}


def critic(state: State) -> State:
    prompt = (
        f"Pergunta: {state['question']}\n\n{state['context']}\n\n"
        f"Resposta a avaliar:\n{state['draft']}\n\n"
        'Responda JSON: {"verified": true|false, "issues": "<o que falta/está errado, ou vazio>"}'
    )
    data = llm.complete_json(prompt, system=CRITIC_SYSTEM)
    verified = bool(data.get("verified"))
    issues = "" if verified else str(data.get("issues", "resposta não sustentada pelo contexto"))
    trace = state.get("trace", [])
    trace.append(f"critic: verified={verified}" + (f" — {issues}" if issues else ""))
    return {"verified": verified, "issues": issues, "trace": trace}


def finalizer(state: State) -> State:
    trace = state.get("trace", [])
    trace.append("finalizer: resposta consolidada")
    return {"answer": state["draft"], "trace": trace}


def _route_after_critic(state: State) -> str:
    if state.get("verified") or state.get("attempts", 0) > config.MAX_REVISIONS:
        return "done"
    return "revise"


def build_app():
    g = StateGraph(State)
    g.add_node("supervisor", supervisor)
    g.add_node("retriever", retriever)
    g.add_node("reader", reader)
    g.add_node("critic", critic)
    g.add_node("finalizer", finalizer)

    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "retriever")
    g.add_edge("retriever", "reader")
    g.add_edge("reader", "critic")
    g.add_conditional_edges("critic", _route_after_critic, {"revise": "reader", "done": "finalizer"})
    g.add_edge("finalizer", END)
    return g.compile()


def answer(question: str) -> dict:
    app = build_app()
    final = app.invoke({"question": question, "trace": []})
    return {
        "question": question,
        "answer": final.get("answer", ""),
        "verified": final.get("verified", False),
        "seeds": final.get("retr", {}).get("seeds", []),
        "facts": final.get("retr", {}).get("facts", []),
        "trace": final.get("trace", []),
    }
