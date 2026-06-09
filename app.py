"""
Deploy Gradio - Classificador de Potencial da Economia Espacial.

Uso local:
    python app.py

Para criar um link publico temporario do Gradio:
    GRADIO_SHARE=1 python app.py
"""

from __future__ import annotations

import os

import gradio as gr
import joblib
import pandas as pd


MODEL_PATH = "outputs/modelo_potencial_espacial.joblib"
SCHEMA_PATH = "outputs/schema_space_economy.joblib"

modelo = joblib.load(MODEL_PATH)
schema = joblib.load(SCHEMA_PATH)

FEATURES = schema["features"]
CLASS_NAMES = schema["classes"]


def montar_entrada(
    ano,
    spaceports,
    lancamentos_ano,
    satelites_operados,
    orcamento_publico,
    investimento_privado,
    pib,
    forca_stem,
    banda_larga,
    score_regulatorio,
    score_downstream,
    demanda_defesa,
    risco_detritos,
    custo_lancamento,
    necessidade_desastres,
):
    df = pd.DataFrame(
        [
            {
                "ano": ano,
                "spaceports": spaceports,
                "lancamentos_ano": lancamentos_ano,
                "satelites_operados": satelites_operados,
                "orcamento_publico_espacial_bilhoes_usd": orcamento_publico,
                "investimento_privado_bilhoes_usd": investimento_privado,
                "pib_bilhoes_usd": pib,
                "forca_trabalho_stem_mil": forca_stem,
                "penetracao_banda_larga_pct": banda_larga,
                "score_regulatorio": score_regulatorio,
                "score_mercado_downstream": score_downstream,
                "demanda_defesa_score": demanda_defesa,
                "risco_detritos_orbitais": risco_detritos,
                "custo_lancamento_usd_kg": custo_lancamento,
                "necessidade_monitoramento_desastres_score": necessidade_desastres,
            }
        ]
    )

    gdp_safe = df["pib_bilhoes_usd"].clip(lower=1)
    launches_safe = df["lancamentos_ano"].clip(lower=0) + 1
    df["intensidade_investimento_privado"] = df["investimento_privado_bilhoes_usd"] / gdp_safe
    df["orcamento_espacial_pct_pib"] = df["orcamento_publico_espacial_bilhoes_usd"] / gdp_safe
    df["satelites_por_lancamento"] = df["satelites_operados"] / launches_safe
    df["densidade_talentos_stem"] = df["forca_trabalho_stem_mil"] / gdp_safe
    df["prontidao_mercado"] = (
        0.40 * df["penetracao_banda_larga_pct"]
        + 0.35 * df["score_mercado_downstream"]
        + 0.25 * df["score_regulatorio"]
    ) / 100
    df["custo_relativo_lancamento"] = df["custo_lancamento_usd_kg"] / 15000
    return df[FEATURES]


def prever_potencial(*valores):
    entrada = montar_entrada(*valores)
    pred = int(modelo.predict(entrada)[0])
    nivel = CLASS_NAMES[pred]

    probabilidades = modelo.predict_proba(entrada)[0]
    tabela_prob = pd.DataFrame(
        {
            "classe": CLASS_NAMES,
            "probabilidade": [round(float(p), 4) for p in probabilidades],
        }
    )
    return f"Potencial previsto da economia espacial: {nivel}", tabela_prob


with gr.Blocks(title="Economia Espacial - IA/ML") as app:
    gr.Markdown(
        "# Potencial da Economia Espacial\n\n"
        "Classifica uma regiao/pais em Baixo, Medio ou Alto potencial para "
        "desenvolvimento da economia espacial a partir de indicadores de "
        "infraestrutura, investimento, mercado e risco orbital."
    )
    with gr.Row():
        with gr.Column():
            ano = gr.Slider(2015, 2026, value=2026, step=1, label="Ano")
            spaceports = gr.Slider(0, 18, value=3, step=1, label="Spaceports")
            lancamentos = gr.Slider(0, 140, value=8, step=1, label="Lancamentos por ano")
            satelites = gr.Slider(1, 2500, value=95, step=1, label="Satelites operados")
            orcamento = gr.Number(label="Orcamento publico espacial (US$ bi)", value=2.5)
        with gr.Column():
            investimento = gr.Number(label="Investimento privado (US$ bi)", value=3.2)
            pib = gr.Number(label="PIB (US$ bi)", value=1200.0)
            forca_stem = gr.Number(label="Forca de trabalho STEM (mil)", value=520.0)
            banda_larga = gr.Slider(0, 100, value=72, step=1, label="Banda larga (%)")
            regulatorio = gr.Slider(0, 100, value=68, step=1, label="Score regulatorio")
        with gr.Column():
            downstream = gr.Slider(0, 100, value=65, step=1, label="Mercado downstream")
            defesa = gr.Slider(0, 100, value=58, step=1, label="Demanda de defesa")
            detritos = gr.Slider(0, 100, value=32, step=1, label="Risco de detritos orbitais")
            custo = gr.Number(label="Custo de lancamento (US$/kg)", value=4800.0)
            desastres = gr.Slider(0, 100, value=55, step=1, label="Monitoramento de desastres")

    resultado = gr.Textbox(label="Resultado", lines=2)
    probs = gr.Dataframe(label="Probabilidades por classe", headers=["classe", "probabilidade"])
    botao = gr.Button("Classificar potencial", variant="primary")
    botao.click(
        prever_potencial,
        inputs=[
            ano,
            spaceports,
            lancamentos,
            satelites,
            orcamento,
            investimento,
            pib,
            forca_stem,
            banda_larga,
            regulatorio,
            downstream,
            defesa,
            detritos,
            custo,
            desastres,
        ],
        outputs=[resultado, probs],
    )


if __name__ == "__main__":
    app.launch(
        share=os.getenv("GRADIO_SHARE", "0") == "1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
