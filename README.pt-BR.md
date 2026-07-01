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

## Notas de projeto (sendo honesto)

- **Modelos locais são pequenos.** `llama3.2:3b` em CPU é o trade-off por custo zero
  e operação 100% offline; um modelo maior ou uma API elevaria a qualidade das
  respostas. A camada de provider torna essa troca trivial.
- **A avaliação é LLM-as-judge**, no espírito do Ragas (faithfulness + acerto
  factual em um golden set). Plugar o Ragas de verdade é o próximo passo natural.
- **A extração de entidades** usa um prompt JSON restrito em vez de tool-calling, o
  que é mais confiável com modelos locais pequenos.

## Estrutura do repositório

```
graphrag-multiagent/
├── docker-compose.yml          # neo4j, qdrant, ollama, app
├── corpus/                     # a base de conhecimento determinística (.md)
└── app/graphrag/
    ├── ingest.py               # corpus -> Qdrant (vetores) + Neo4j (grafo)
    ├── retrieval.py            # híbrido: busca vetorial + travessia de grafo
    ├── agents.py               # LangGraph: Supervisor/Leitor/Verificador
    ├── evaluate.py             # avaliação estilo Ragas (LLM-as-judge)
    ├── llm.py / stores.py      # cliente Ollama + clientes Neo4j/Qdrant
    └── main.py                 # CLI (ingest / ask / graph / eval)
```
