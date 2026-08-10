**English** · [Português](README.pt-BR.md)

# GraphRAG Multi-Agent

LangGraph · Neo4j · Qdrant · Ollama

Most "chat with your documents" demos do one thing: embed the text, find the
chunks that look similar to your question, and hope the answer is in there. That
falls apart the moment a question needs *reasoning across facts* — "who leads the
team that maintains the product the recommender is built on?" No single chunk says
that. The answer lives in the connections between facts.

This project goes after exactly that. It reads a corpus, extracts a **knowledge
graph** (entities and the relationships between them) into Neo4j, and also indexes
the text in Qdrant. At query time it combines both — vector search for the relevant
passages, graph traversal for the multi-hop connections — and hands the result to a
small team of **agents orchestrated with LangGraph**: a Supervisor that plans, a
Reader that answers, and a Fact-Checker that verifies the answer against the sources
and can send it back for revision.

Everything runs locally with Ollama. No API keys, no cloud cost.

## Why this is interesting

Plain semantic RAG retrieves *isolated* fragments. It's great for "what does the
document say about X", and weak for anything that requires chaining facts together.
Two ideas fix that here:

- **GraphRAG.** Instead of only storing text, we extract entities (people, teams,
  products, projects) and their relationships into a graph. A question about one
  entity can then pull in everything connected to it, several hops away — which is
  exactly what multi-hop questions need.
- **Multi-agent with self-correction.** A single LLM call is a coin flip on hard
  questions. Here a Fact-Checker agent audits the Reader's answer against the
  retrieved context; if it isn't fully supported, it goes back for another pass.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        C[Corpus .md] --> E[LLM extraction]
        E -->|entities + relations| NEO[(Neo4j\nknowledge graph)]
        C --> EMB[embeddings] --> QD[(Qdrant\nvectors)]
    end
    Q[Question] --> SUP{{Supervisor}}
    SUP --> RET[Retriever\nvector + graph]
    RET --> NEO
    RET --> QD
    RET --> READ[Reader]
    READ --> FC[Fact-Checker]
    FC -->|not supported| READ
    FC -->|verified| OUT[Answer + trace]
```

**Ingestion.** Each document is embedded (chunks → Qdrant) and passed through the
LLM in JSON mode to extract a typed graph (`Person`, `Team`, `Product`, `Project`
and predicates like `LEADS`, `MAINTAINS`, `BUILT_ON`, `REPORTS_TO`) that is merged
into Neo4j.

**Hybrid retrieval.** The question is embedded for a vector search, *and* the
entities it mentions are used as seeds to traverse the graph up to 3 hops — so the
context includes both relevant passages and the chain of connected facts.

**The agents (LangGraph).** A `StateGraph` wires Supervisor → Retriever → Reader →
Fact-Checker, with a conditional edge that loops Reader ↔ Fact-Checker until the
answer is verified (or a revision limit is hit).

## Stack

| Piece | Role |
|---|---|
| **Ollama** | local LLM (`llama3.2:3b`) + embeddings (`nomic-embed-text`) — zero cost |
| **Neo4j** | the knowledge graph (entities + relationships), traversed with Cypher |
| **Qdrant** | vector store for the text chunks |
| **LangGraph** | orchestrates the multi-agent state machine |

> Provider-agnostic by design: the LLM client is a thin wrapper, so swapping Ollama
> for Claude or OpenAI is a one-file change. Ollama is the default to keep it free
> and offline.

## Running it locally

You need Docker with Compose.

```bash
# 1. Bring everything up. The first boot pulls the Ollama models (~2.3 GB).
docker compose up -d --build

# 2. Wait for the models, then ingest the corpus (Qdrant + Neo4j)
docker compose exec app python -m graphrag.main ingest

# 3. Ask a multi-hop question
docker compose exec app python -m graphrag.main ask \
  "Quem lidera a equipe que mantém o produto sobre o qual o Recomendador Aurora é construído?"

# 4. Inspect the extracted graph, or run the evaluation
docker compose exec app python -m graphrag.main graph
docker compose exec app python -m graphrag.main eval
```

With `make`: `make up`, `make ingest`, `make ask q="..."`, `make graph`, `make eval`.

UIs: Neo4j Browser http://localhost:7474 (`neo4j` / `graphrag123`) ·
Qdrant http://localhost:6333/dashboard.

## The corpus

A small, deterministic knowledge base about a fictional retailer (**Aurora Varejo**)
— people, teams, products and projects — deliberately wired so that the interesting
questions need 2–3 hops through the graph (e.g. *Recomendador Aurora* → built on
*Lakehouse Aurora* → maintained by *Plataforma de Dados* → led by **Bruno Alves**).

## Verified end-to-end

Ingestion produced a graph of **19 entities and 31 relationships** from the 5-doc
corpus (14 chunks in Qdrant). On the hard 3-hop question, the hybrid retriever
surfaced the exact chain and the agents ran with a self-correction loop:

```
question: "Quem lidera a equipe que mantém o produto sobre o qual
           o Recomendador Aurora é construído?"

trace: supervisor → retriever(4 chunks, 22 facts, seed=Recomendador Aurora)
       → reader → critic(verified=False) → reader[revise] → critic → finalizer
graph facts included:
       Recomendador Aurora -[CONSUMES]->  Lakehouse Aurora
       Plataforma de Dados -[MAINTAINS]-> Lakehouse Aurora
       Bruno Alves         -[LEADS]->     Plataforma de Dados
answer: "Bruno Alves"   ✓
```

A second question — *"A quem Carla Dias se reporta?"* — answered **"Ana Ribeiro"**
(clean 2-hop). The retrieval consistently surfaces the right facts; the honest
limitation is generation quality on the smallest model (see below).

## The eval gate (DeepEval in CI)

"How do you know a prompt change didn't degrade the RAG?" — this repo answers that
with a **merge-blocking eval gate**. Every PR touching `app/`, `corpus/` or `evals/`
runs a [DeepEval](https://deepeval.com) suite against a versioned golden set
(`evals/golden_set.json`, 30 cases, 15 of them multi-hop); if a score drops below
threshold, **the PR does not merge**.

Four checks per case:

| Check | What it catches | Gate |
|---|---|---|
| Factual hit (substring) | the answer misses a required fact | hard fail |
| Faithfulness | the answer says things the retrieved context doesn't support | median ≥ 0.80 |
| Answer relevancy | the answer talks around the question | median ≥ 0.75 |
| Multi-hop completeness (G-Eval) | the answer stops at an intermediate fact instead of completing the chain | median ≥ 0.70 |

Design choices that make the gate trustworthy rather than flaky:

- **Median of 3 judge runs per metric** (`EVAL_RUNS`). LLM-as-judge is stochastic
  even at temperature 0 with small models; the median absorbs it.
- **The pipeline runs once per question** (session cache) — only the judge repeats.
  Gate cost stays linear in the golden set, not in runs × metrics.
- **Two scopes.** PRs run a fast 8-case subset (`EVAL_SCOPE=ci`); the nightly
  scheduled run covers all 30 (`EVAL_SCOPE=full`).
- **Local judge, zero cost.** The judge is the same Ollama the pipeline uses
  (`evals/judge.py`), so CI needs no API key. Thresholds are calibrated against
  *this* judge — they gate regressions, they are not absolute quality truth.

```bash
# with the stack up (make up && make ingest):
pip install -r evals/requirements.txt
make eval-gate    # PR subset (8 cases, median of 3)
make eval-full    # entire golden set (30 cases)
```

The workflow lives in `.github/workflows/eval-gate.yml`.

## Design notes (being honest)

- **Local models are small.** `llama3.2:3b` on CPU is the trade-off for zero cost
  and full offline operation; a larger model or an API would raise answer quality.
  The provider seam makes that switch trivial.
- **A 3B judge is a weak judge.** It scores generously and noisily compared to a
  frontier model. The gate design compensates (median-of-N, thresholds calibrated
  per judge), but treat the scores as regression signal, not absolute quality.
- **CPU CI is slow.** The PR gate takes ~15-25 min on a GitHub runner because
  Ollama runs on CPU. That's the price of zero API cost; pointing `JUDGE_MODEL` at
  a paid provider via secrets makes it minutes.
- **Entity extraction** uses a constrained JSON prompt rather than tool-calling,
  which is more reliable with small local models.

## Repository layout

```
graphrag-multiagent/
├── docker-compose.yml          # neo4j, qdrant, ollama, app
├── corpus/                     # the deterministic knowledge base (.md)
├── evals/                      # the merge-blocking eval gate (DeepEval)
│   ├── golden_set.json         # 30 versioned cases (15 multi-hop) + ci subset
│   ├── judge.py                # local Ollama judge (DeepEvalBaseLLM)
│   ├── test_eval_gate.py       # faithfulness / relevancy / multi-hop G-Eval
│   └── conftest.py             # pipeline runs once per question (cache)
├── .github/workflows/
│   └── eval-gate.yml           # PR gate (subset) + nightly (full set)
└── app/graphrag/
    ├── ingest.py               # corpus -> Qdrant (vectors) + Neo4j (graph)
    ├── retrieval.py            # hybrid: vector search + graph traversal
    ├── agents.py               # LangGraph: Supervisor/Reader/Fact-Checker
    ├── evaluate.py             # legacy quick eval (kept for `make eval`)
    ├── llm.py / stores.py      # Ollama client + Neo4j/Qdrant clients
    └── main.py                 # CLI (ingest / ask / graph / eval)
```
