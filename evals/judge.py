"""Juiz local para o DeepEval — Ollama, custo zero, sem chave de API.

O DeepEval usa um LLM-as-judge para pontuar as métricas. Aqui o juiz é o mesmo
Ollama do pipeline (modelo configurável via JUDGE_MODEL), com temperatura 0 e
saída JSON confinada por schema — os dois requisitos para um gate estável.

Honestidade: um juiz de 3B parâmetros infla/varia scores mais que um modelo
grande. Por isso o gate usa mediana de N execuções e thresholds calibrados
contra ESTE juiz (ver test_eval_gate.py) — os scores são um portão relativo de
regressão, não uma verdade absoluta de qualidade.
"""
from __future__ import annotations

import json
import os

import requests
from deepeval.models.base_model import DeepEvalBaseLLM

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", os.getenv("LLM_MODEL", "llama3.2:3b"))


class OllamaJudge(DeepEvalBaseLLM):
    """Adapter DeepEval -> Ollama /api/chat (JSON mode, temperatura 0)."""

    def __init__(self, model: str = JUDGE_MODEL, url: str = OLLAMA_URL):
        self.model = model
        self.url = url

    # --- interface DeepEvalBaseLLM ---------------------------------------
    def load_model(self):  # noqa: D102 — nada a carregar; API remota
        return self.model

    def generate(self, prompt: str, schema=None):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0, "seed": 42},
        }
        if schema is not None:
            # confina a saída ao JSON schema do pydantic model pedido pela métrica
            payload["format"] = schema.model_json_schema()
        r = requests.post(f"{self.url}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        if schema is not None:
            try:
                return schema.model_validate_json(content)
            except Exception:
                # recorte defensivo do primeiro objeto JSON
                start, end = content.find("{"), content.rfind("}")
                return schema.model_validate_json(content[start:end + 1])
        return content

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return f"ollama/{self.model}"
