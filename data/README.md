# Dados públicos do recorte acadêmico

| Base | Arquivo original | Referência no projeto |
| --- | --- | --- |
| Inep · Censo Escolar 2025, versão 2 | `censo_escolar_2025.zip` (arquivo local com as tabelas de escolas e matrículas em CSV) | Extração inicial do recorte municipal em 23/11/2026 |
| Inep · Taxas de Rendimento Escolar, escolas, 2025 | `tx_rend_escolas_2025.zip` (XLSX) | Importação inicial em 24/11/2026 |
| Cadastro público de escolas de Serro | `escolas_serro.csv` do Tecendo Redes | Coordenadas históricas com a respectiva fonte declarada por linha |

- [Inep · Microdados do Censo Escolar](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar)
- [Inep · Taxas de Rendimento Escolar](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais/taxas-de-rendimento-escolar)
- [Inep · Nota técnica sobre as Taxas de Rendimento Escolar](https://download.inep.gov.br/publicacoes/institucionais/estatisticas_e_indicadores/taxas_de_rendimento_escolar_2025_editoracao_13_02_26.pdf)

O arquivo `processed/escolas_mg_2025.csv.gz` contém somente variáveis escolares públicas, uma linha por escola. A seleção inclui escolas federais, estaduais e municipais, em funcionamento e com oferta comum dos anos finais em Minas Gerais. Por isso, o recorte em Serro tem 8 unidades elegíveis, enquanto a conferência anterior, que também alcançava escolas fora desse filtro, localizou 10 taxas disponíveis. O alvo vem exclusivamente da coluna técnica `3_CAT_FUN_AF`, referente à taxa de abandono dos anos finais. O corte é a presença de taxa reportada acima de zero. Ao ler outra base, ausência de taxa continua sem classe.

Os ZIPs originais, que são volumosos, são referenciados pelas páginas oficiais. Para reconstruir a base, obtenha os arquivos de 2025 e execute na raiz:

```powershell
.\.venv\Scripts\python.exe -m src.prepare --censo CAMINHO_DO_ZIP_CENSO --rendimento CAMINHO_DO_ZIP_RENDIMENTO
```

O parâmetro opcional `--mapa` recebe o cadastro geográfico original do projeto, se disponível. Sem ele, o comando reaproveita apenas o arquivo de coordenadas públicas já incluído no repositório. O arquivo `processed/proveniencia.json` registra as chaves, a cobertura e o SHA-256 das fontes efetivamente utilizadas.
