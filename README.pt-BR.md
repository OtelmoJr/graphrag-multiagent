[English](README.md) · **Português**

# GraphRAG Multi-Agente

LangGraph · Neo4j · Qdrant · Ollama

A maioria das demos de "converse com seus documentos" faz uma coisa só: gera
embeddings do texto, acha os trechos parecidos com a pergunta e torce para a
resposta estar ali. Isso desmorona no instante em que a pergunta exige *raciocínio
entre fatos* — "quem lidera a equipe que mantém o produto sobre o qual o
recomendador é construído?". Nenhum trecho isolado diz isso. A resposta vive nas
conexões entre os fatos.

Este projeto ataca exatamente esse ponto. Ele lê um corpus, extrai um **grafo de
conhecimento** (entidades e as relações entre elas) para o Neo4j e também indexa o
texto no Qdrant. Na hora da pergunta, combina os dois — busca vetorial para os
trechos relevantes, travessia de grafo para as conexões multi-hop — e entrega o
resultado a um pequeno time de **agentes orquestrados com LangGraph**: um Supervisor
que planeja, um Leitor que responde e um Verificador de fatos que audita a resposta
contra as fontes e pode devolvê-la para revisão.

Tudo roda local com Ollama. Sem chaves de API, sem custo de nuvem.

## Por que isso é interessante

O RAG semântico puro recupera fragmentos *isolados*. É ótimo para "o que o documento
diz sobre X" e fraco para qualquer coisa que exija encadear fatos. Duas ideias
resolvem isso aqui:

- **GraphRAG.** Em vez de só guardar texto, extraímos entidades (pessoas, equipes,
  produtos, projetos) e suas relações para um grafo. Uma pergunta sobre uma entidade
  passa a puxar tudo que está conectado a ela, a vários saltos de distância — que é
  exatamente o que perguntas multi-hop exigem.
- **Multi-agente com auto-correção.** Uma única chamada de LLM é cara ou coroa em
  perguntas difíceis. Aqui um agente Verificador audita a resposta do Leitor contra
  o contexto recuperado; se não estiver sustentada, ela volta para outra passada.

## Como funciona

```mermaid
flowchart LR
    subgraph Ingestao
        C[Corpus .md] --> E[Extração por LLM]
        E -->|entidades + relações| NEO[(Neo4j\ngrafo de conhecimento)]
        C --> EMB[embeddings] --> QD[(Qdrant\nvetores)]
    end
    Q[Pergunta] --> SUP{{Supervisor}}
    SUP --> RET[Retriever\nvetor + grafo]
    RET --> NEO
    RET --> QD
    RET --> READ[Leitor]
    READ --> FC[Verificador]
    FC -->|não sustentada| READ
    FC -->|verificada| OUT[Resposta + trace]
```

**Ingestão.** Cada documento é vetorizado (trechos → Qdrant) e passa pelo LLM em
modo JSON para extrair um grafo tipado (`Person`, `Team`, `Product`, `Project` e
predicados como `LEADS`, `MAINTAINS`, `BUILT_ON`, `REPORTS_TO`) que é mesclado no
Neo4j.

**Retrieval híbrido.** A pergunta é vetorizada para a busca vetorial *e* as
entidades que ela menciona viram sementes para percorrer o grafo até 3 saltos — de
modo que o contexto inclui tanto os trechos relevantes quanto a cadeia de fatos
conectados.

**Os agentes (LangGraph).** Um `StateGraph` liga Supervisor → Retriever → Leitor →
Verificador, com uma aresta condicional que faz o loop Leitor ↔ Verificador até a
resposta ser verificada (ou atingir o limite de revisões).

## Stack

| Peça | Papel |
|---|---|
| **Ollama** | LLM local (`llama3.2:3b`) + embeddings (`nomic-embed-text`) — custo zero |
| **Neo4j** | o grafo de conhecimento (entidades + relações), percorrido com Cypher |
| **Qdrant** | armazenamento vetorial dos trechos de texto |
| **LangGraph** | orquestra a máquina de estados multi-agente |

> Provider-agnostic por design: o cliente de LLM é um wrapper fino, então trocar
> Ollama por Claude ou OpenAI é mudança de um arquivo só. Ollama é o padrão para
> manter tudo grátis e offline.

## Rodando na sua máquina

Precisa de Docker com Compose.

```bash
# 1. Sobe tudo. O primeiro boot baixa os modelos do Ollama (~2,3 GB).
docker compose up -d --build

# 2. Espere os modelos e faça a ingestão do corpus (Qdrant + Neo4j)
docker compose exec app python -m graphrag.main ingest

# 3. Faça uma pergunta multi-hop
docker compose exec app python -m graphrag.main ask \
  "Quem lidera a equipe que mantém o produto sobre o qual o Recomendador Aurora é construído?"

# 4. Inspecione o grafo extraído, ou rode a avaliação
docker compose exec app python -m graphrag.main graph
docker compose exec app python -m graphrag.main eval
```

Com `make`: `make up`, `make ingest`, `make ask q="..."`, `make graph`, `make eval`.

Interfaces: Neo4j Browser http://localhost:7474 (`neo4j` / `graphrag123`) ·
Qdrant http://localhost:6333/dashboard.

## O corpus

Uma base de conhecimento pequena e determinística sobre um varejista fictício
(**Aurora Varejo**) — pessoas, equipes, produtos e projetos — propositalmente
montada para que as perguntas interessantes exijam de 2 a 3 saltos pelo grafo (ex.:
*Recomendador Aurora* → construído sobre o *Lakehouse Aurora* → mantido pela
*Plataforma de Dados* → liderada por **Bruno Alves**).

## Verificado de ponta a ponta

A ingestão gerou um grafo de **19 entidades e 31 relações** a partir do corpus de 5
documentos (14 trechos no Qdrant). Na pergunta difícil de 3 saltos, o retriever
híbrido trouxe a cadeia exata e os agentes rodaram com o loop de auto-correção:

```
pergunta: "Quem lidera a equipe que mantém o produto sobre o qual
           o Recomendador Aurora é construído?"

trace: supervisor → retriever(4 trechos, 22 fatos, seed=Recomendador Aurora)
       → reader → critic(verified=False) → reader[revisão] → critic → finalizer
fatos do grafo incluíam:
       Recomendador Aurora -[CONSUMES]->  Lakehouse Aurora
       Plataforma de Dados -[MAINTAINS]-> Lakehouse Aurora
       Bruno Alves         -[LEADS]->     Plataforma de Dados
resposta: "Bruno Alves"   ✓
```

Uma segunda pergunta — *"A quem Carla Dias se reporta?"* — respondeu **"Ana
Ribeiro"** (2 saltos, resposta limpa). O retrieval traz os fatos certos de forma
consistente; a limitação honesta é a qualidade de geração no menor modelo (veja
abaixo).

## O eval gate (DeepEval no CI)

"Como você sabe que uma mudança de prompt não degradou o RAG?" — este repo responde
com um **gate de merge bloqueante**. Todo PR que toca `app/`, `corpus/` ou `evals/`
roda uma suíte [DeepEval](https://deepeval.com) contra um golden set versionado
(`evals/golden_set.json`, 30 casos, 15 multi-hop); se um score cair abaixo do
threshold, **o PR não mergeia**.

Quatro checagens por caso:

| Checagem | O que pega | Gate |
|---|---|---|
| Acerto factual (substring) | a resposta não contém um fato exigido | falha dura |
| Faithfulness | a resposta afirma coisas que o contexto recuperado não sustenta | mediana ≥ 0.80 |
| Answer relevancy | a resposta tangencia a pergunta | mediana ≥ 0.75 |
| Completude multi-hop (G-Eval) | a resposta para num fato intermediário em vez de completar a cadeia | mediana ≥ 0.70 |

Escolhas de design que tornam o gate confiável em vez de flaky:

- **Mediana de 3 execuções do juiz por métrica** (`EVAL_RUNS`). LLM-as-judge é
  estocástico mesmo a temperatura 0 com modelos pequenos; a mediana absorve isso.
- **O pipeline roda uma vez por pergunta** (cache de sessão) — só o juiz repete.
  O custo do gate fica linear no golden set, não em runs × métricas.
- **Dois escopos.** PRs rodam um subset rápido de 8 casos (`EVAL_SCOPE=ci`); o run
  agendado noturno cobre os 30 (`EVAL_SCOPE=full`).
- **Juiz local, custo zero.** O juiz é o mesmo Ollama do pipeline
  (`evals/judge.py`), então o CI não precisa de chave de API. Os thresholds são
  calibrados contra *este* juiz — servem de portão de regressão, não de verdade
  absoluta de qualidade.

```bash
# com a stack de pé (make up && make ingest):
pip install -r evals/requirements.txt
make eval-gate    # subset de PR (8 casos, mediana de 3)
make eval-full    # golden set inteiro (30 casos)
```

O workflow está em `.github/workflows/eval-gate.yml`.

## Notas de projeto (sendo honesto)

- **Modelos locais são pequenos.** `llama3.2:3b` em CPU é o trade-off por custo zero
  e operação 100% offline; um modelo maior ou uma API elevaria a qualidade das
  respostas. A camada de provider torna essa troca trivial.
- **Um juiz de 3B é um juiz fraco.** Pontua com mais generosidade e ruído que um
  modelo de fronteira. O design do gate compensa (mediana de N, thresholds
  calibrados por juiz), mas trate os scores como sinal de regressão, não qualidade
  absoluta.
- **CI em CPU é lento.** O gate de PR leva ~15-25 min num runner do GitHub porque o
  Ollama roda em CPU. É o preço do custo zero de API; apontar `JUDGE_MODEL` para um
  provedor pago via secrets reduz para minutos.
- **A extração de entidades** usa um prompt JSON restrito em vez de tool-calling, o
  que é mais confiável com modelos locais pequenos.

## Estrutura do repositório

```
graphrag-multiagent/
├── docker-compose.yml          # neo4j, qdrant, ollama, app
├── corpus/                     # a base de conhecimento determinística (.md)
├── evals/                      # o eval gate bloqueante de merge (DeepEval)
│   ├── golden_set.json         # 30 casos versionados (15 multi-hop) + subset ci
│   ├── judge.py                # juiz Ollama local (DeepEvalBaseLLM)
│   ├── test_eval_gate.py       # faithfulness / relevancy / G-Eval multi-hop
│   └── conftest.py             # pipeline roda uma vez por pergunta (cache)
├── .github/workflows/
│   └── eval-gate.yml           # gate de PR (subset) + noturno (set completo)
└── app/graphrag/
    ├── ingest.py               # corpus -> Qdrant (vetores) + Neo4j (grafo)
    ├── retrieval.py            # híbrido: busca vetorial + travessia de grafo
    ├── agents.py               # LangGraph: Supervisor/Leitor/Verificador
    ├── evaluate.py             # avaliação rápida legada (mantida no `make eval`)
    ├── llm.py / stores.py      # cliente Ollama + clientes Neo4j/Qdrant
    └── main.py                 # CLI (ingest / ask / graph / eval)
```
