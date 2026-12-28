# Registro de experimentos

Execuções em 27/12/2026, com semente 42 e validação cruzada de cinco dobras por município. A AP é o critério principal de seleção. F1 e recall de validação usam limiar 0,50.

| Execução | Modelo | Parâmetros principais | AP média ± DP | ROC-AUC média ± DP | F1 médio ± DP | Recall médio ± DP | Decisão |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Dummy | strategy=prior | 0,490 ± 0,001 | 0,500 ± 0,000 | 0,000 ± 0,000 | 0,000 ± 0,000 | Referência sem preditores |
| 2 | Regressão logística | alpha=1, max_iter=500 | 0,683 ± 0,022 | 0,737 ± 0,028 | 0,690 ± 0,039 | 0,720 ± 0,065 | Referência linear |
| 3 | Floresta aleatória | 140 árvores, max_depth=7, min_samples_leaf=18 | 0,713 ± 0,027 | 0,752 ± 0,024 | 0,701 ± 0,027 | 0,762 ± 0,062 | Selecionado pela AP |
| 4 | Floresta aleatória 2 | 140 árvores, max_depth=11, min_samples_leaf=12 | 0,712 ± 0,022 | 0,751 ± 0,024 | 0,699 ± 0,028 | 0,753 ± 0,059 | AP média inferior |

Somente o modelo selecionado foi avaliado no teste retido. [Métricas do teste, parâmetros completos e resultados por dobra](resultados/avaliacao.json).

Rastro local no MLflow reproduzível com `python -m src.track`. Cada execução recebe os parâmetros, métricas de validação e a indicação de seleção. O teste é registrado somente na execução selecionada.
