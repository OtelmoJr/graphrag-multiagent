"""Eval gate: PR só mergeia se o RAG não regredir no golden set.

Três métricas DeepEval por caso, cada uma com mediana de EVAL_RUNS execuções do
juiz (estabiliza o LLM-as-judge; ver evals/judge.py):

  faithfulness      : a resposta é sustentada pelo contexto recuperado?
  answer relevancy  : a resposta endereça a pergunta feita?
  multi-hop G-Eval  : (só hops>1) a resposta encadeia TODOS os fatos exigidos,
                      em vez de responder por semelhança superficial?

Mais o baseline barato que já existia: acerto factual por substring.

Thresholds calibrados contra o juiz local (llama3.2:3b) — ajuste via env se
trocar o modelo do juiz. EVAL_SCOPE=ci roda o subset de PR; =full, o set todo.
"""
from __future__ import annotations

import os
import statistics

import pytest
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase

try:  # deepeval >= 4.x renomeou os params; mantém compat com 3.x
    from deepeval.test_case import SingleTurnParams as CaseParams
except ImportError:  # pragma: no cover
    from deepeval.test_case import LLMTestCaseParams as CaseParams

from conftest import load_cases
from judge import OllamaJudge

# --- gate config (env-overridable) -----------------------------------------
RUNS = int(os.getenv("EVAL_RUNS", "3"))
T_FAITHFULNESS = float(os.getenv("THRESHOLD_FAITHFULNESS", "0.80"))
T_RELEVANCY = float(os.getenv("THRESHOLD_RELEVANCY", "0.75"))
T_MULTIHOP = float(os.getenv("THRESHOLD_MULTIHOP", "0.70"))

JUDGE = OllamaJudge()
CASES = load_cases()
IDS = [c["id"] for c in CASES]


def median_score(metric_factory, test_case: LLMTestCase, runs: int = RUNS) -> float:
    """Mediana de N medições — cada run instancia a métrica (estado interno limpo)."""
    scores = []
    for _ in range(runs):
        metric = metric_factory()
        metric.measure(test_case)
        scores.append(metric.score)
    return statistics.median(scores)


def _test_case(case: dict, answers: dict) -> LLMTestCase:
    got = answers[case["id"]]
    return LLMTestCase(
        input=case["question"],
        actual_output=got["answer"],
        retrieval_context=[got["context"]],
    )


# --- baseline factual (barato, sem juiz) ------------------------------------
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_factual_hit(case, pipeline_answers):
    answer = pipeline_answers[case["id"]]["answer"].lower()
    missing = [f for f in case["expected_facts"] if f.lower() not in answer]
    assert not missing, f"resposta não contém fatos esperados: {missing}"


# --- faithfulness ------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_faithfulness(case, pipeline_answers):
    tc = _test_case(case, pipeline_answers)
    score = median_score(
        lambda: FaithfulnessMetric(threshold=T_FAITHFULNESS, model=JUDGE,
                                   include_reason=False), tc)
    assert score >= T_FAITHFULNESS, (
        f"faithfulness {score:.2f} < {T_FAITHFULNESS} (mediana de {RUNS} runs)")


# --- answer relevancy ----------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_answer_relevancy(case, pipeline_answers):
    tc = _test_case(case, pipeline_answers)
    score = median_score(
        lambda: AnswerRelevancyMetric(threshold=T_RELEVANCY, model=JUDGE,
                                      include_reason=False), tc)
    assert score >= T_RELEVANCY, (
        f"answer relevancy {score:.2f} < {T_RELEVANCY} (mediana de {RUNS} runs)")


# --- completude multi-hop (G-Eval) -------------------------------------------
MULTIHOP = [c for c in CASES if c["hops"] > 1]


def _multihop_metric():
    return GEval(
        name="Multi-hop completeness",
        criteria=(
            "A pergunta exige encadear fatos de mais de uma fonte. Avalie se a "
            "resposta percorre a cadeia completa de fatos até a entidade final "
            "correta, em vez de parar num fato intermediário ou responder por "
            "semelhança superficial com o texto."
        ),
        evaluation_params=[CaseParams.INPUT,
                           CaseParams.ACTUAL_OUTPUT,
                           CaseParams.RETRIEVAL_CONTEXT],
        model=JUDGE,
        threshold=T_MULTIHOP,
    )


@pytest.mark.parametrize("case", MULTIHOP, ids=[c["id"] for c in MULTIHOP])
def test_multihop_completeness(case, pipeline_answers):
    tc = _test_case(case, pipeline_answers)
    score = median_score(_multihop_metric, tc)
    assert score >= T_MULTIHOP, (
        f"multi-hop completeness {score:.2f} < {T_MULTIHOP} (mediana de {RUNS} runs)")
