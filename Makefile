.PHONY: help up models ingest ask eval eval-gate eval-full graph logs down clean

help:
	@echo "up        - sobe Neo4j, Qdrant, Ollama e o app (baixa os modelos no boot)"
	@echo "ingest    - popula Qdrant (vetores) e Neo4j (grafo de conhecimento)"
	@echo "ask q=.   - roda o pipeline multi-agente (ex: make ask q='sua pergunta')"
	@echo "eval      - avaliação legada no golden set (acerto factual + faithfulness)"
	@echo "eval-gate - gate DeepEval: subset de PR (8 casos, mediana de 3 runs)"
	@echo "eval-full - gate DeepEval: golden set completo (30 casos)"
	@echo "graph     - imprime as relações do grafo"
	@echo "down/clean - derruba (clean apaga volumes)"

up:
	docker compose up -d --build

ingest:
	docker compose exec app python -m graphrag.main ingest

ask:
	docker compose exec app python -m graphrag.main ask "$(q)"

eval:
	docker compose exec app python -m graphrag.main eval

# Gate DeepEval — roda no host contra a stack do compose (Ollama/Neo4j/Qdrant
# expostos em localhost). Instale antes: pip install -r evals/requirements.txt
eval-gate:
	cd evals && EVAL_SCOPE=ci pytest -v --tb=short test_eval_gate.py

eval-full:
	cd evals && EVAL_SCOPE=full pytest -v --tb=short test_eval_gate.py

graph:
	docker compose exec app python -m graphrag.main graph

logs:
	docker compose logs -f ollama-init

down:
	docker compose down

clean:
	docker compose down -v
