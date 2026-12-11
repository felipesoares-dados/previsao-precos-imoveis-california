# Previsão de preços de imóveis na Califórnia

Projeto de regressão que estima o **valor mediano das casas** de grupos de blocos censitários da
Califórnia (censo dos EUA de 1990). Cobre o caminho completo: análise exploratória, limpeza
reprodutível, análise geográfica por condado e comparação de modelos com scikit-learn.

**Resultado:** o modelo final (Ridge com features polinomiais de grau 3) erra em média
**US$ 35 mil (18,5% do valor médio das casas)** no conjunto de teste e explica **73%** da variação
dos preços (R² = 0,734), contra R² = 0,668 da regressão linear simples.

![Valor mediano das casas e renda mediana por condado](relatorios/imagens/03_mapas_condados.png)

## Resultados

Avaliação em 3.513 linhas (20% dos dados), separadas **antes** de qualquer decisão de modelagem e
estratificadas por faixa de renda:

| Modelo | RMSE (US$) | MAE (US$) | R² |
|---|---|---|---|
| **Ridge (grau 3, alpha = 10)** | **49.464** | **35.012** | **0,734** |
| Regressão linear (referência) | 55.257 | 41.084 | 0,668 |
| Dummy (sempre a média) | 95.972 | 76.971 | 0,000 |

O valor médio das casas no conjunto de teste é de US$ 189.306.

![Comparação dos modelos na validação cruzada](relatorios/imagens/04_comparacao_modelos.png)

O que os notebooks mostram:

- Os dados brutos têm **valores truncados**: 4,7% das casas estão no teto de US$ 500.001 e 6,2% têm idade 52, o máximo registrado. Essas linhas foram removidas para o modelo não aprender um preço que não é real.
- A renda mediana é o preditor mais forte (correlação de 0,69 com o valor), mas **a localização carrega informação além da renda**: San Francisco tem renda mediana menor que Orange e Contra Costa e valor mediano maior que os dois.
- Ridge e ElasticNet ficaram praticamente empatados na validação cruzada (RMSE de 50,9 mil contra 51,6 mil, diferença menor que o desvio entre os folds).
- O modelo **superestima as casas mais baratas e subestima as mais caras**: viés médio de +US$ 18 mil nos 20% mais baixos e de −US$ 44 mil nos 20% mais altos.

## Estrutura do projeto

```
├── .env.exemplo
├── .gitignore
├── ambiente.yml            <- Ambiente conda para rodar os notebooks e o app
├── home.py                 <- Aplicativo Streamlit
├── requirements.txt        <- Dependências do app na nuvem (Streamlit Community Cloud)
├── LICENSE
├── README.md
│
├── dados/                  <- Só o gdf_counties.parquet (usado pelo app) está no repositório
│
├── modelos/
│   ├── ridge_holdout_target_quantile.joblib    <- Modelo final deste projeto (notebook 04)
│   └── ridge_polyfeat_target_quantile.joblib   <- Modelo do material do curso (treinado com todos os dados)
│
├── notebooks/
│   ├── 01-fs-analise-exploratoria.ipynb
│   ├── 02-fs-limpeza-e-engenharia-de-atributos.ipynb
│   ├── 03-fs-analise-geografica.ipynb
│   ├── 04-fs-modelagem.ipynb
│   └── src/                <- Código reutilizado pelos notebooks (config, graficos, models, auxiliares)
│
├── referencias/            <- Dicionário de dados
│
└── relatorios/
    ├── imagens/            <- Figuras geradas pelos notebooks
    └── mapa_valor_mediano_por_condado.html   <- Mapa interativo (abrir no navegador)
```

Cada notebook termina com uma seção de conclusões.

## Como reproduzir

1. Crie o ambiente:

   ```bash
   conda env create -f ambiente.yml
   conda activate previsao-precos-imoveis-california
   ```

2. Coloque na pasta `dados/` os arquivos de entrada (o `gdf_counties.parquet`, com as medianas por condado e os polígonos, vem do material do curso e já está no repositório, pois o app depende dele):
   - `housing.csv.zip`: o dataset *California Housing Prices* compactado (ver Créditos);
   - `california_counties.geojson`: contornos dos condados da Califórnia, usado no notebook 03.

3. Execute os notebooks **na ordem 01 → 02 → 03 → 04**. O notebook 02 gera o `dados/housing_clean.parquet`
   que o 03 e o 04 leem. Os resultados são determinísticos (`random_state = 42`).

O modelo salvo só carrega de forma confiável com as versões do `ambiente.yml`, principalmente a do
scikit-learn (1.5.1, no Python 3.12). Em versões a partir da 1.7 o arquivo `.joblib` não abre.

## Aplicativo

O `home.py` é um app em Streamlit: você escolhe o condado, ajusta a idade dos imóveis e a renda média e clica em **Prever preço**. O mapa destaca o condado escolhido e colore os demais pelo valor mediano das casas. As características do condado (cômodos, população, domicílios, proximidade do oceano) vêm das medianas do próprio condado.

Para rodar localmente, com o ambiente ativo:

```bash
streamlit run home.py
```

Versão publicada: https://previsao-precos-imoveis-california.streamlit.app

## Decisões técnicas

- **Limpeza explícita e conferida.** As regras do notebook 02 mostram quantas linhas cada uma remove (20.640 → 17.564) e o resultado é comparado com o arquivo limpo do projeto.
- **Teste separado desde o início.** Comparação e ajuste de hiperparâmetros usam validação cruzada (5 folds) só no treino; o teste é medido uma vez.
- **Pré-processamento dentro do pipeline**, para a validação cruzada não vazar informação entre treino e validação.
- **Alvo transformado** com `QuantileTransformer`, porque o preço tem distribuição assimétrica; as previsões voltam para dólares automaticamente.
- **Mapa leve:** os polígonos dos condados são simplificados antes de ir para o HTML.

## Limitações

- Os dados são de **1990**: o projeto demonstra a metodologia e não serve para estimar preços atuais.
- As casas com valor truncado (acima de US$ 500 mil) foram removidas, então o modelo não cobre esse segmento.
- O grau polinomial 3 é o limite da grade pesquisada, e os coeficientes de um modelo polinomial não são interpretáveis um a um.
- Não foram testados modelos baseados em árvores.

## Próximos passos

- Comparar com um modelo baseado em árvores (como gradient boosting).
- Permitir informar as características do imóvel (cômodos, população) em vez de usar as medianas do condado.

## Créditos

- **Estrutura do projeto:** baseada no [Modelo de projeto de ciência de dados](https://github.com/chicolucio), de Francisco Bustamante, usado como modelo para este portfólio e licenciado sob MIT (ver `LICENSE`, que mantém o aviso de copyright dele). Alguns arquivos de apoio vêm do material do curso do mesmo autor.
- **Dados:** [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices/data) (Kaggle), derivado do censo dos EUA de 1990.

Autor: Felipe Soares Oliveira
