from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
MUTUAL_INFO_FIXED = partial(mutual_info_classif, random_state=RANDOM_STATE)
CLASS_NAMES = ["Baixo", "Medio", "Alto"]
TARGET_COL = "potencial_economia_espacial"

RAW_FEATURES = [
    "ano",
    "spaceports",
    "lancamentos_ano",
    "satelites_operados",
    "orcamento_publico_espacial_bilhoes_usd",
    "investimento_privado_bilhoes_usd",
    "pib_bilhoes_usd",
    "forca_trabalho_stem_mil",
    "penetracao_banda_larga_pct",
    "score_regulatorio",
    "score_mercado_downstream",
    "demanda_defesa_score",
    "risco_detritos_orbitais",
    "custo_lancamento_usd_kg",
    "necessidade_monitoramento_desastres_score",
]

ENGINEERED_FEATURES = [
    "intensidade_investimento_privado",
    "orcamento_espacial_pct_pib",
    "satelites_por_lancamento",
    "densidade_talentos_stem",
    "prontidao_mercado",
    "custo_relativo_lancamento",
]

FEATURES = RAW_FEATURES + ENGINEERED_FEATURES


def generate_space_economy_dataset(n_rows: int = 1500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a deterministic synthetic dataset for the space economy case."""
    rng = np.random.default_rng(seed)

    regioes = np.array(
        [
            "America do Norte",
            "Europa",
            "Asia-Pacifico",
            "America Latina",
            "Oriente Medio",
            "Africa",
        ]
    )
    region_prob = np.array([0.20, 0.22, 0.25, 0.13, 0.10, 0.10])
    region = rng.choice(regioes, size=n_rows, p=region_prob)
    year = rng.integers(2015, 2027, size=n_rows)

    maturity_map = {
        "America do Norte": 1.35,
        "Europa": 1.20,
        "Asia-Pacifico": 1.15,
        "Oriente Medio": 0.95,
        "America Latina": 0.75,
        "Africa": 0.55,
    }
    maturity = np.array([maturity_map[r] for r in region]) * (1 + 0.018 * (year - 2015))

    gdp = rng.lognormal(mean=np.log(850), sigma=0.95, size=n_rows) * maturity
    gdp = np.clip(gdp, 35, 26000)

    stem = rng.lognormal(mean=np.log(420), sigma=0.75, size=n_rows) * maturity
    stem = np.clip(stem, 12, 7000)

    broadband = rng.normal(58 + 17 * (maturity - 0.7) + 1.3 * (year - 2015), 11, n_rows)
    broadband = np.clip(broadband, 12, 98)

    regulatory = rng.normal(47 + 18 * (maturity - 0.75) + 0.9 * (year - 2015), 13, n_rows)
    regulatory = np.clip(regulatory, 5, 100)

    downstream = rng.normal(44 + 20 * (maturity - 0.70) + 0.018 * np.sqrt(gdp) * 10, 14, n_rows)
    downstream = np.clip(downstream, 5, 100)

    defense = rng.normal(42 + 13 * (maturity - 0.65), 18, n_rows)
    defense = np.clip(defense, 1, 100)

    disaster_need = rng.normal(48 + np.where(np.isin(region, ["America Latina", "Africa", "Asia-Pacifico"]), 13, 0), 17, n_rows)
    disaster_need = np.clip(disaster_need, 1, 100)

    private_investment = (
        rng.gamma(shape=2.2, scale=0.42, size=n_rows)
        * maturity
        * (broadband / 60)
        * (regulatory / 55)
        * np.sqrt(gdp / 850)
    )
    private_investment = np.clip(private_investment, 0.01, 95)

    public_budget = (
        rng.gamma(shape=2.0, scale=0.36, size=n_rows)
        * maturity
        * (defense / 50)
        * np.sqrt(gdp / 900)
    )
    public_budget = np.clip(public_budget, 0.01, 80)

    spaceports_lambda = np.clip(0.15 + 0.55 * maturity + public_budget / 9 + regulatory / 120, 0.1, 12)
    spaceports = rng.poisson(spaceports_lambda)
    spaceports = np.clip(spaceports, 0, 18)

    launch_lambda = np.clip(
        0.2 + 0.9 * spaceports + public_budget / 3.5 + private_investment / 4.2 + defense / 45,
        0.1,
        95,
    )
    launches = rng.poisson(launch_lambda)
    launches = np.clip(launches, 0, 140)

    satellites_lambda = np.clip(
        3 + 3.2 * launches + public_budget * 2.7 + private_investment * 2.3 + downstream / 4,
        1,
        1200,
    )
    satellites = rng.poisson(satellites_lambda)
    satellites = np.clip(satellites, 1, 2500)

    launch_cost = rng.normal(8200 - 1350 * maturity - 18 * launches - 10 * regulatory, 1250, n_rows)
    launch_cost = np.clip(launch_cost, 900, 15000)

    debris_risk = rng.normal(24 + 0.055 * satellites + 0.13 * launches + 8 * (maturity - 0.75), 12, n_rows)
    debris_risk = np.clip(debris_risk, 1, 100)

    df = pd.DataFrame(
        {
            "regiao": region,
            "ano": year,
            "spaceports": spaceports,
            "lancamentos_ano": launches,
            "satelites_operados": satellites,
            "orcamento_publico_espacial_bilhoes_usd": public_budget.round(3),
            "investimento_privado_bilhoes_usd": private_investment.round(3),
            "pib_bilhoes_usd": gdp.round(2),
            "forca_trabalho_stem_mil": stem.round(2),
            "penetracao_banda_larga_pct": broadband.round(2),
            "score_regulatorio": regulatory.round(2),
            "score_mercado_downstream": downstream.round(2),
            "demanda_defesa_score": defense.round(2),
            "risco_detritos_orbitais": debris_risk.round(2),
            "custo_lancamento_usd_kg": launch_cost.round(2),
            "necessidade_monitoramento_desastres_score": disaster_need.round(2),
        }
    )

    df = add_engineered_features(df)
    score = (
        0.18 * np.log1p(df["investimento_privado_bilhoes_usd"])
        + 0.14 * np.log1p(df["orcamento_publico_espacial_bilhoes_usd"])
        + 0.13 * np.log1p(df["satelites_operados"])
        + 0.12 * np.log1p(df["lancamentos_ano"])
        + 0.10 * df["prontidao_mercado"]
        + 0.10 * (df["score_regulatorio"] / 100)
        + 0.08 * (df["penetracao_banda_larga_pct"] / 100)
        + 0.06 * (df["demanda_defesa_score"] / 100)
        + 0.05 * (df["necessidade_monitoramento_desastres_score"] / 100)
        - 0.07 * (df["custo_lancamento_usd_kg"] / 15000)
        - 0.05 * (df["risco_detritos_orbitais"] / 100)
        + rng.normal(0, 0.075, n_rows)
    )
    df["indice_potencial_espacial"] = np.clip(score, 0, None).round(4)
    df[TARGET_COL] = pd.qcut(
        df["indice_potencial_espacial"].rank(method="first"),
        q=3,
        labels=CLASS_NAMES,
    )
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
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
    return df


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURES].copy()
    y = df[TARGET_COL].map({name: i for i, name in enumerate(CLASS_NAMES)}).astype(int)
    return X, y


def build_models() -> dict[str, Pipeline]:
    selector = SelectKBest(score_func=MUTUAL_INFO_FIXED, k=12)
    return {
        "RandomForest": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("selector", selector),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "MLPClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("selector", SelectKBest(score_func=MUTUAL_INFO_FIXED, k=12)),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        early_stopping=True,
                        max_iter=700,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("selector", SelectKBest(score_func=MUTUAL_INFO_FIXED, k=12)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=320,
                        max_depth=4,
                        learning_rate=0.08,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="multi:softprob",
                        eval_metric="mlogloss",
                        random_state=RANDOM_STATE,
                        verbosity=0,
                    ),
                ),
            ]
        ),
    }


def train_and_compare(X: pd.DataFrame, y: pd.Series) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    models = build_models()
    rows = []
    fitted = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        rows.append(
            {
                "modelo": name,
                "acuracia": accuracy_score(y_test, pred),
                "f1_macro": f1_score(y_test, pred, average="macro"),
                "precisao_macro": precision_score(y_test, pred, average="macro"),
                "recall_macro": recall_score(y_test, pred, average="macro"),
            }
        )
        fitted[name] = pipeline

    metrics = pd.DataFrame(rows).sort_values(["f1_macro", "acuracia"], ascending=False)
    best_name = metrics.iloc[0]["modelo"]
    best_pipeline = fitted[best_name]
    best_pred = best_pipeline.predict(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metrics": metrics,
        "models": fitted,
        "best_name": best_name,
        "best_pipeline": best_pipeline,
        "best_pred": best_pred,
        "classification_report": classification_report(
            y_test,
            best_pred,
            target_names=CLASS_NAMES,
            digits=3,
            output_dict=True,
        ),
    }


def selected_feature_names(pipeline: Pipeline) -> list[str]:
    support = pipeline.named_steps["selector"].get_support()
    return [feature for feature, keep in zip(FEATURES, support) if keep]


def transformed_selected_frame(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    scaled = pipeline.named_steps["scaler"].transform(X)
    selected = pipeline.named_steps["selector"].transform(scaled)
    return pd.DataFrame(selected, columns=selected_feature_names(pipeline), index=X.index)


def make_figures(df: pd.DataFrame, result: dict, outputs_dir: Path) -> dict:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics = result["metrics"]
    best_pipeline = result["best_pipeline"]
    best_name = result["best_name"]
    y_test = result["y_test"]
    best_pred = result["best_pred"]

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=TARGET_COL, order=CLASS_NAMES, hue=TARGET_COL, palette="viridis", legend=False)
    plt.title("Distribuicao do alvo sintetico")
    plt.xlabel("Potencial de economia espacial")
    plt.ylabel("Registros")
    plt.tight_layout()
    plt.savefig(outputs_dir / "01_distribuicao_alvo.png", dpi=140, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(11, 8))
    corr_cols = FEATURES + ["indice_potencial_espacial"]
    corr = df[corr_cols].corr(numeric_only=True)
    sns.heatmap(corr, cmap="RdBu_r", center=0, linewidths=0.2)
    plt.title("Correlacao das variaveis numericas")
    plt.tight_layout()
    plt.savefig(outputs_dir / "02_correlacao_features.png", dpi=140, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width / 2, metrics["acuracia"], width, label="Acuracia", color="steelblue")
    ax.bar(x + width / 2, metrics["f1_macro"], width, label="F1-macro", color="darkorange")
    ax.axhline(1 / 3, linestyle="--", color="crimson", linewidth=1, label="Acaso (3 classes)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["modelo"], rotation=10)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Valor")
    ax.set_title("Comparacao de desempenho dos modelos")
    ax.grid(alpha=0.25, axis="y")
    ax.legend()
    for i, value in enumerate(metrics["f1_macro"]):
        ax.text(i + width / 2, value + 0.015, f"{value:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(outputs_dir / "03_comparativo_modelos.png", dpi=140, bbox_inches="tight")
    plt.close()

    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Matriz de confusao - {best_name}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(outputs_dir / "04_matriz_confusao_melhor_modelo.png", dpi=140, bbox_inches="tight")
    plt.close()

    shap_info = create_shap_outputs(result, outputs_dir)
    return shap_info


def create_shap_outputs(result: dict, outputs_dir: Path) -> dict:
    pipeline = result["best_pipeline"]
    if "XGBClassifier" not in result["best_name"] and "RandomForest" not in result["best_name"]:
        pipeline = result["models"]["XGBClassifier"]

    X_train_sel = transformed_selected_frame(pipeline, result["X_train"])
    X_test_sel = transformed_selected_frame(pipeline, result["X_test"])
    model = pipeline.named_steps["model"]

    sample_size = min(300, len(X_test_sel))
    sample = X_test_sel.sample(sample_size, random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        shap_for_alto = shap_values[2]
    elif getattr(shap_values, "ndim", 0) == 3:
        shap_for_alto = shap_values[:, :, 2]
    else:
        shap_for_alto = shap_values

    plt.figure()
    shap.summary_plot(shap_for_alto, sample, show=False, max_display=12)
    plt.title("SHAP summary - classe Alto potencial")
    plt.tight_layout()
    plt.savefig(outputs_dir / "05_shap_summary_alto.png", dpi=140, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_for_alto).mean(axis=0)
    shap_importance = (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap_alto": mean_abs})
        .sort_values("mean_abs_shap_alto", ascending=False)
        .reset_index(drop=True)
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=shap_importance.head(12),
        x="mean_abs_shap_alto",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
    )
    plt.title("Importancia SHAP - classe Alto potencial")
    plt.xlabel("|SHAP| medio")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(outputs_dir / "06_shap_importancia_alto.png", dpi=140, bbox_inches="tight")
    plt.close()

    return {
        "modelo_interpretado": type(model).__name__,
        "classe_interpretada": "Alto",
        "features_selecionadas": list(sample.columns),
        "top_shap": shap_importance.head(10).to_dict(orient="records"),
        "background_rows": int(len(X_train_sel)),
        "sample_rows": int(sample_size),
    }


def save_artifacts(df: pd.DataFrame, result: dict, shap_info: dict, base_dir: str | Path = ".") -> None:
    base = Path(base_dir)
    data_dir = base / "data"
    outputs_dir = base / "outputs"
    data_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    df.to_csv(data_dir / "economia_espacial_sintetico.csv", index=False)
    joblib.dump(result["best_pipeline"], outputs_dir / "modelo_potencial_espacial.joblib")
    joblib.dump(
        {
            "features": FEATURES,
            "raw_features": RAW_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
            "classes": CLASS_NAMES,
            "target": TARGET_COL,
            "best_model": result["best_name"],
        },
        outputs_dir / "schema_space_economy.joblib",
    )

    report = {
        "dataset": {
            "linhas": int(len(df)),
            "colunas": int(df.shape[1]),
            "fonte": "Dataset sintetico criado com apoio de IA generativa e seed fixa em Python.",
        },
        "melhor_modelo": result["best_name"],
        "metricas": result["metrics"].to_dict(orient="records"),
        "classification_report": result["classification_report"],
        "shap": shap_info,
    }
    with open(outputs_dir / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def run_pipeline(base_dir: str | Path = ".") -> dict:
    base = Path(base_dir)
    df = generate_space_economy_dataset()
    X, y = prepare_xy(df)
    result = train_and_compare(X, y)
    shap_info = make_figures(df, result, base / "outputs")
    save_artifacts(df, result, shap_info, base)
    return {"df": df, "result": result, "shap_info": shap_info}


if __name__ == "__main__":
    run = run_pipeline(Path(__file__).resolve().parents[1])
    print(run["result"]["metrics"].round(4).to_string(index=False))
    print(f"Melhor modelo: {run['result']['best_name']}")
