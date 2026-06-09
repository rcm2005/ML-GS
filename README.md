---
title: ML-GS Economia Espacial
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
python_version: 3.11
short_description: Classificador de potencial da economia espacial com IA/ML e SHAP.
---

# Pipeline de IA/ML para Economia Espacial

**GS - Generative AI for Engineering**

Este projeto desenvolve um pipeline completo de Inteligencia Artificial e Machine Learning para classificar o **potencial de desenvolvimento da economia espacial** de uma regiao/pais em tres classes: **Baixo**, **Medio** e **Alto**.

O objetivo e apoiar decisoes de politica publica e investimento em infraestrutura espacial, considerando lancamentos, satelites, orcamento publico, investimento privado, maturidade regulatoria, mercado downstream, demanda de defesa, conectividade e riscos orbitais.

---

## Entrega

| Item exigido | Implementacao no projeto |
|---|---|
| Dados com API ou IA generativa | Dataset sintetico criado com apoio de IA generativa e seed fixa em Python |
| Minimo de 1.000 linhas e 10 colunas | `data/economia_espacial_sintetico.csv` tem **1.500 linhas** e **24 colunas** |
| Duas ou mais tecnicas de IA/ML | RandomForest, XGBClassifier e MLPClassifier |
| Pipeline completo | Pre-processamento, engenharia de atributos, selecao, treino, validacao, escolha do melhor modelo e deploy |
| Interpretabilidade | SHAP para explicar a classe **Alto potencial** |
| Deploy | Interface Gradio em `app.py` |
| GitHub/README | Codigo organizado, README com metodologia e instrucoes |

---

## Fonte dos Dados

Como o enunciado permite dataset sintetico gerado por IA generativa, foi criado um conjunto de dados com cenario plausivel de Economia Espacial.

Arquivo gerado:

```text
data/economia_espacial_sintetico.csv
```

Dimensoes:

- **1.500 registros**
- **24 colunas**
- Anos entre **2015 e 2026**
- Regioes: America do Norte, Europa, Asia-Pacifico, America Latina, Oriente Medio e Africa

Principais variaveis:

- `spaceports`
- `lancamentos_ano`
- `satelites_operados`
- `orcamento_publico_espacial_bilhoes_usd`
- `investimento_privado_bilhoes_usd`
- `pib_bilhoes_usd`
- `forca_trabalho_stem_mil`
- `penetracao_banda_larga_pct`
- `score_regulatorio`
- `score_mercado_downstream`
- `demanda_defesa_score`
- `risco_detritos_orbitais`
- `custo_lancamento_usd_kg`
- `necessidade_monitoramento_desastres_score`

Alvo:

```text
potencial_economia_espacial = Baixo | Medio | Alto
```

---

## Metodologia

O pipeline principal esta em:

```text
src/pipeline_space_economy.py
```

Etapas:

1. Geracao do dataset sintetico com `RANDOM_STATE = 42`.
2. Engenharia de atributos:
   - intensidade de investimento privado
   - orcamento espacial como proporcao do PIB
   - satelites por lancamento
   - densidade de talentos STEM
   - prontidao de mercado
   - custo relativo de lancamento
3. Divisao treino/teste estratificada.
4. Pre-processamento com `StandardScaler`.
5. Selecao de atributos com `SelectKBest(mutual_info_classif)`.
6. Treinamento e comparacao de tres modelos.
7. Escolha do melhor modelo por F1-macro.
8. Interpretabilidade com SHAP.
9. Salvamento do modelo e deploy via Gradio.

---

## Modelos Testados

| Modelo | Tecnica |
|---|---|
| RandomForest | Ensemble baseado em arvores |
| XGBClassifier | Gradient Boosting |
| MLPClassifier | Rede neural multicamadas |

---

## Resultados

Resultados salvos em:

```text
outputs/metricas.json
```

| Modelo | Acuracia | F1-macro | Precisao macro | Recall macro |
|---|---:|---:|---:|---:|
| RandomForest | 0.811 | 0.809 | 0.809 | 0.811 |
| XGBClassifier | 0.795 | 0.794 | 0.793 | 0.795 |
| MLPClassifier | 0.795 | 0.792 | 0.795 | 0.795 |

Melhor modelo: **RandomForest**.

Arquivos visuais:

- `outputs/01_distribuicao_alvo.png`
- `outputs/02_correlacao_features.png`
- `outputs/03_comparativo_modelos.png`
- `outputs/04_matriz_confusao_melhor_modelo.png`
- `outputs/05_shap_summary_alto.png`
- `outputs/06_shap_importancia_alto.png`

---

## Interpretabilidade com SHAP

Foi utilizado SHAP para interpretar a classe **Alto potencial**. As variaveis mais influentes foram:

| Variavel | Interpretacao |
|---|---|
| `investimento_privado_bilhoes_usd` | Maior investimento privado aumenta o potencial de expansao comercial |
| `satelites_operados` | Mais satelites indicam maturidade operacional |
| `orcamento_publico_espacial_bilhoes_usd` | Politicas publicas e compras governamentais sustentam o setor |
| `lancamentos_ano` | Frequencia de lancamentos mostra capacidade de acesso ao espaco |
| `prontidao_mercado` | Conectividade, regulacao e mercado downstream favorecem crescimento |

---

## Como Executar

Instalacao:

```bash
pip install -r requirements.txt
```

Para executar o notebook localmente, instale tambem as dependencias de desenvolvimento:

```bash
pip install -r requirements-dev.txt
```

Executar pipeline completo:

```bash
python src/pipeline_space_economy.py
```

Executar notebook:

```bash
python -m jupyter notebook GS_Economia_Espacial.ipynb
```

Executar app local:

```bash
python app.py
```

O Gradio abre localmente em:

```text
http://127.0.0.1:7860
```

Gerar link publico do Gradio:

```bash
GRADIO_SHARE=1 python app.py
```

No Windows PowerShell:

```powershell
$env:GRADIO_SHARE="1"; python app.py
```

---

## Publicacao

O projeto ja esta versionado localmente em Git na branch `main`.

Para publicar no GitHub pela conta da equipe:

```bash
git remote add origin https://github.com/rcm2005/gs-economia-espacial.git
git push -u origin main
```

Para disponibilizar a aplicacao, publique este projeto no Hugging Face Spaces ou execute o Gradio com link publico:

```powershell
$env:GRADIO_SHARE="1"; python app.py
```

Use o URL do repositorio publicado e o URL exibido pelo Gradio ou Hugging Face Spaces como links de entrega.

---

## Estrutura

```text
.
├── app.py
├── GS_Economia_Espacial.ipynb
├── README.md
├── requirements.txt
├── data/
│   └── economia_espacial_sintetico.csv
├── outputs/
│   ├── modelo_potencial_espacial.joblib
│   ├── schema_space_economy.joblib
│   ├── metricas.json
│   └── *.png
└── src/
    └── pipeline_space_economy.py
```
