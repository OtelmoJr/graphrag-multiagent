# Produtos internos

A Aurora Varejo mantém três produtos internos principais:

- **Lakehouse Aurora** — plataforma central de dados, mantida pela equipe
  Plataforma de Dados. É a fonte de dados de toda a análise da empresa.
- **Recomendador Aurora** — sistema de recomendação, mantido pela equipe de
  Machine Learning. É construído sobre o Lakehouse Aurora.
- **Painel Executivo** — dashboard de indicadores, mantido pela equipe
  Plataforma de Dados. Consome os dados do Lakehouse Aurora.

Como o Recomendador Aurora e o Painel Executivo dependem do Lakehouse Aurora,
qualquer indisponibilidade do Lakehouse afeta os dois produtos.
