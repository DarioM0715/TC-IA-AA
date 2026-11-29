"""Módulo 5: orquestación de la cadena completa de decisión.

Datos → [M1/M3: modelo ML] → P(impago) → [M2: difuso] → recomendación.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.fuzzy_module import RiesgoCreditoFuzzy


def cadena_decision(modelo, difuso: RiesgoCreditoFuzzy, X: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una tabla trazable con probabilidad, riesgo y recomendación."""
    probabilidad = modelo.predict_proba(X)[:, 1]
    salidas = difuso.evaluar_muchos(probabilidad, X["PAY_0"].to_numpy())

    tabla = pd.DataFrame(
        [{k: v for k, v in salida.items() if k != "pertenencias"} for salida in salidas]
    )
    tabla.insert(0, "decision_ml", (probabilidad >= 0.5).astype(int))
    return tabla


def tasa_por_nivel(tabla: pd.DataFrame, real: np.ndarray) -> pd.DataFrame:
    """Tasa de impago real por nivel de riesgo difuso."""
    filas = []
    for nivel in ("Bajo", "Medio", "Alto"):
        mask = tabla["nivel"].to_numpy() == nivel
        filas.append(
            {
                "nivel": nivel,
                "n_casos": int(mask.sum()),
                "tasa_impago": float(np.asarray(real)[mask].mean()) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(filas).set_index("nivel")
