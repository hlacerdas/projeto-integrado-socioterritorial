# Tecendo Redes · Abandono escolar nos anos finais

**Projeto Integrado em Ciência de Dados da Unimontes · Hudson Lacerda**

Este trabalho acadêmico parte de um projeto real. O diagnóstico socioterritorial do **Tecendo Redes de Proteção** é executado pela Fundação CRIASER, em Serro (MG). Desenvolvi o diagnóstico no exercício do cargo de **Analista de Dados Socioterritoriais**, para subsidiar a escolha de temas e estratégias das ações preventivas nas escolas. A instituição foi consultada sobre o aproveitamento acadêmico. A propriedade intelectual do projeto socioterritorial é de Hudson Lacerda. A autoria do recorte acadêmico é individual, e a execução institucional do Tecendo Redes é creditada à Fundação CRIASER.

## Pergunta

As características públicas das escolas ajudam a distinguir unidades com taxa de abandono acima de zero nos anos finais do ensino fundamental? O produto mostra uma leitura escolar e territorial para apoiar a revisão de indicadores pela equipe do Tecendo Redes e pela Secretaria Municipal de Educação. O desfecho é uma taxa oficial de 2025, registrada no âmbito da escola. Modelamos presença de taxa positiva, independentemente da magnitude.

## Resultado

O Censo Escolar e as taxas de rendimento do Inep foram cruzados por código de escola e município. O recorte tem **4.301 escolas públicas ativas com oferta comum dos anos finais**, entre as quais 8 escolas de Serro reservadas para demonstração. A floresta aleatória foi selecionada pela precisão média na validação por município. Na avaliação estadual retida, obteve **AP 0,741**, **ROC-AUC 0,780**, **F1 0,739** e **recall 92,6%**.

A taxa de captura foi **387/403 em escolas urbanas** e **3/18 em escolas rurais**. Com o corte 0,39, o modelo sinalizou **635/859** escolas do teste. Em um cenário ilustrativo limitado a 20% do teste, revisariam-se 172 escolas e seriam encontrados 132 dos 421 casos com taxa positiva. O ganho operacional e a adequação em áreas rurais ainda requerem validação com as equipes.

## Execução local no Windows

Use Python **3.12**. Em PowerShell, partindo da raiz do repositório:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Abra `http://localhost:8501`. O repositório contém a base pública derivada e o modelo treinado, suficientes para reproduzir a demonstração sem baixar os ZIPs originais. O mapa de localização em Serro usa coordenadas históricas e pode depender de acesso aos mapas de fundo. As outras visualizações funcionam com os arquivos locais.

Para reproduzir o treino e gerar as tabelas SHAP:

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.explain
.\.venv\Scripts\python.exe -m src.track
```

O último comando replica os experimentos no MLflow local. O [registro de experimentos](experiments_log.md) e o JSON de avaliação podem ser consultados diretamente. Nos notebooks, use o kernel do mesmo ambiente e abra a partir da raiz ou da pasta `notebooks`.

## Entregas da disciplina

| Etapa | Material |
| --- | --- |
| M1 · Escopo | [Ficha de escopo em PDF](entregas/01_Ficha_de_Escopo.pdf) |
| M2 · Exploração | [Notebook de EDA](notebooks/01_Analise_Exploratoria.ipynb) |
| M3 · Modelagem | [Relatório](entregas/03_Relatorio_de_Modelagem.pdf), [notebook](notebooks/02_Modelagem.ipynb) e [log](experiments_log.md) |
| M4 · Dashboard e SHAP | [Aplicativo Streamlit](app/app.py) e [notebook SHAP](notebooks/03_Interpretabilidade.ipynb) |
| M5 · Apresentação | [Baixar slides em PowerPoint](entregas/05_Apresentacao_Tecendo_Redes.pptx?raw=1) · [Ver slides em PDF](entregas/05_Apresentacao_Tecendo_Redes.pdf) |

A reflexão individual acompanha a entrega ao Moodle em arquivo separado.

## Dados e limites

A validação é retrospectiva, com uma edição do Censo e das taxas de rendimento. A taxa oficial tem regras de divulgação e arredondamento. O modelo estima um escore da classe **taxa publicada acima de zero**, em nível de escola. Esse escore e o SHAP descrevem padrões no modelo, com desempenho heterogêneo por zona. A finalidade é apoiar investigação e diálogo institucional. Relatos, questionários e outros registros individuais do diagnóstico de campo ficam no projeto institucional.

A base derivada, as fontes, as datas de acesso documentadas no projeto e a reprodução da extração estão em [Dados e fontes](data/README.md). Consulte também a [declaração de uso de inteligência artificial](prompts_log.md).
