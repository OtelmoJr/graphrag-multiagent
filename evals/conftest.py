"""Fixtures do eval gate.

Roda o pipeline UMA vez por pergunta (cache de sessão) — as métricas julgam a
mesma resposta N vezes; quem repete é o juiz, não o pipeline. Isso mantém o
custo do gate linear no golden set, não em N × métricas.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# torna o pacote graphrag importável quando rodando fora do container
APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

GOLDEN = Path(__file__).parent / "golden_set.json"


def load_cases() -> list[dict]:
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
    scope = os.getenv("EVAL_SCOPE", "ci").lower()
    if scope == "ci":
        cases = [c for c in cases if c.get("ci")]
    return cases


@pytest.fixture(scope="session")
def pipeline_answers() -> dict[str, dict]:
    """{case_id: {answer, context}} — o pipeline real, uma execução por pergunta."""
    from graphrag import agents, retrieval  # import tardio: exige stack de pé

    out: dict[str, dict] = {}
    for case in load_cases():
        res = agents.answer(case["question"])
        ctx = retrieval.format_context(retrieval.hybrid_retrieve(case["question"]))
        out[case["id"]] = {"answer": res["answer"], "context": ctx}
    return out
