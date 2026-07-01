.PHONY: help up models ingest ask eval graph logs down clean

help:
	@echo "up      - sobe Neo4j, Qdrant, Ollama e o app (baixa os modelos no boot)"
	@echo "ingest  - popula Qdrant (vetores) e Neo4j (grafo de conhecimento)"
	@echo "ask q=. - roda o pipeline multi-agente (ex: make ask q='sua pergunta')"
	@echo "eval    - avaliação no golden set (acerto factual + faithfulness)"
	@echo "graph   - imprime as relações do grafo"
	@echo "down/clean - derruba (clean apaga volumes)"

up:
	docker compose up -d --build

ingest:
	docker compose exec app python -m graphrag.main ingest

ask:
	docker compose exec app python -m graphrag.main ask "$(q)"

eval:
	docker compose exec app python -m graphrag.main eval

graph:
	docker compose exec app python -m graphrag.main graph

logs:
	docker compose logs -f ollama-init

down:
	docker compose down

clean:
	docker compose down -v
