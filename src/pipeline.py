"""Módulo 1: pipeline de preprocesamiento y modelos supervisados.

Este archivo centraliza la lógica reutilizable del TC. El notebook
``02_modelado_ml.ipynb`` se encarga de explicarla y ejecutarla.

Puntos de diseño:
- El preprocesamiento vive **dentro** del Pipeline de scikit-learn para que el
  imputer/scaler/one-hot se ajusten solo con los datos de entrenamiento de cada
  pliegue de validación cruzada (evita fuga de datos / data leakage).
- Las variables con códigos (SEX, EDUCATION, MARRIAGE, PAY_*) se tratan como
  categóricas; los importes y AGE como numéricos.
- Se usan clasificadores con pesos de clase porque la clase positiva (impago)
  es solo el ~22 % de los datos.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NUMERIC = (
    ["LIMIT_BAL", "AGE"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0"] + [
    f"PAY_{m}" for m in (2, 3, 4, 5, 6)
]

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def make_preprocessor(columns=None) -> ColumnTransformer:
    """Devuelve el ColumnTransformer numérico + categórico.

    Si se pasa ``columns``, solo conserva las variables de ese subconjunto.
    Esto lo usa el algoritmo genético para evaluar máscaras de características.
    """
    numeric_cols = [c for c in NUMERIC if columns is None or c in columns]
    categorical_cols = [c for c in CATEGORICAL if columns is None or c in columns]

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_cols),
            ("cat", categorical, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_models() -> dict:
    """Modelos a comparar: baseline tonto + dos algoritmos supervisados."""
    return {
        "Dummy (siempre pago)": DummyClassifier(strategy="most_frequent"),
        "Regresión logística": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def make_pipeline(estimator, columns=None) -> Pipeline:
    """Junta el preprocesador con un estimador cualquiera."""
    return Pipeline(
        steps=[("prep", make_preprocessor(columns)), ("clf", estimator)]
    )


def make_cv(n_splits: int = 5) -> StratifiedKFold:
    """Validación cruzada estratificada y reproducible."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_models(X: pd.DataFrame, y: pd.Series, models: dict | None = None, cv=None) -> pd.DataFrame:
    """Evalúa cada modelo con CV y devuelve media ± desviación de cada métrica."""
    models = models or make_models()
    cv = cv or make_cv()

    rows = []
    for name, estimator in models.items():
        scores = cross_validate(
            make_pipeline(estimator),
            X,
            y,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,  # el Random Forest ya paraleliza internamente
            return_train_score=False,
        )
        row = {"modelo": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[metric] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)

    return pd.DataFrame(rows).set_index("modelo")


def evaluate_on_test(model, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, object, object]:
    """Métricas finales en el test intacto. Devuelve también y_pred e y_prob."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
    }
    return metrics, y_pred, y_prob
