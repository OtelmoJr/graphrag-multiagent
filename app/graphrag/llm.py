"""Cliente de LLM e embeddings (Ollama por padrão, custo zero).

Mantido provider-agnostic: para trocar por Claude/OpenAI, bastaria implementar
outra função chat()/embed() atrás da mesma interface.
"""
from __future__ import annotations

import json

import requests

from graphrag import config


def chat(messages: list[dict], temperature: float = 0.0, json_mode: bool = False) -> str:
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def complete(prompt: str, system: str | None = None, **kw) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return chat(messages, **kw)


def complete_json(prompt: str, system: str | None = None) -> dict:
    raw = complete(prompt, system=system, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # tenta recortar o primeiro objeto JSON
        start, end = raw.find("{"), raw.rfind("}")
        return json.loads(raw[start : end + 1]) if start >= 0 else {}


def embed(texts: list[str]) -> list[list[float]]:
    r = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": texts},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["embeddings"]
