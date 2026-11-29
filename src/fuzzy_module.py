"""Módulo 2: sistema de inferencia difusa para riesgo de impago.

Toma dos entradas:
- ``probabilidad``: P(impago) estimada por el modelo de ML del Módulo 1.
- ``retraso``: estado de pago del último mes (PAY_0), mapeado a 0..9.

Devuelve un nivel de riesgo lingüístico (Bajo / Medio / Alto), un valor
defuzzificado 0..100 y una recomendación explicable.

Contribución al TC: el ML aporta la señal estadística; el componente difuso
aporta conocimiento experto explícito y una salida interpretable para la
toma de decisiones.
"""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

RECOMENDACIONES = {
    "Bajo": "APROBAR con seguimiento estándar.",
    "Medio": "REVISAR / aprobar con condiciones (límites o garantía parcial).",
    "Alto": "DERIVAR a revisión humana; no aprobar sin garantía adicional.",
}


class RiesgoCreditoFuzzy:
    """Controlador difuso de riesgo crediticio con 12 reglas."""

    def __init__(self) -> None:
        # ---------- Universos ----------
        self.prob = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "probabilidad")
        self.retraso = ctrl.Antecedent(np.arange(0, 10.01, 0.1), "retraso")
        self.riesgo = ctrl.Consequent(np.arange(0, 100.01, 1), "riesgo")

        # ---------- Funciones de pertenencia ----------
        self.prob["Baja"] = fuzz.trapmf(self.prob.universe, [0.00, 0.00, 0.25, 0.45])
        self.prob["Media"] = fuzz.trimf(self.prob.universe, [0.35, 0.50, 0.65])
        self.prob["Alta"] = fuzz.trapmf(self.prob.universe, [0.55, 0.75, 1.00, 1.00])

        # PAY_0: -2/-1/0 => sin retraso; 1 leve; 2 moderado; >=3 severo.
        self.retraso["Sin retraso"] = fuzz.trimf(self.retraso.universe, [0, 0, 1.2])
        self.retraso["Leve"] = fuzz.trimf(self.retraso.universe, [0.5, 1.2, 1.8])
        self.retraso["Moderado"] = fuzz.trimf(self.retraso.universe, [1.5, 2.2, 3.0])
        self.retraso["Severo"] = fuzz.trapmf(self.retraso.universe, [2.7, 3.5, 9.0, 9.0])

        self.riesgo["Bajo"] = fuzz.trapmf(self.riesgo.universe, [0, 0, 25, 45])
        self.riesgo["Medio"] = fuzz.trimf(self.riesgo.universe, [35, 50, 65])
        self.riesgo["Alto"] = fuzz.trapmf(self.riesgo.universe, [55, 75, 100, 100])

        # En scikit-fuzzy 0.5.x, var[etiqueta] devuelve un objeto Term;
        # la función de pertenencia numérica está en .terms[etiqueta].mf.
        self._nivel_mf = {
            nivel: self.riesgo.terms[nivel].mf
            for nivel in ("Bajo", "Medio", "Alto")
        }

        # ---------- Base de reglas experta ----------
        reglas = [
            ctrl.Rule(self.prob["Baja"] & self.retraso["Sin retraso"], self.riesgo["Bajo"]),
            ctrl.Rule(self.prob["Baja"] & self.retraso["Leve"], self.riesgo["Bajo"]),
            ctrl.Rule(self.prob["Baja"] & self.retraso["Moderado"], self.riesgo["Medio"]),
            ctrl.Rule(self.prob["Baja"] & self.retraso["Severo"], self.riesgo["Medio"]),
            ctrl.Rule(self.prob["Media"] & self.retraso["Sin retraso"], self.riesgo["Bajo"]),
            ctrl.Rule(self.prob["Media"] & self.retraso["Leve"], self.riesgo["Medio"]),
            ctrl.Rule(self.prob["Media"] & self.retraso["Moderado"], self.riesgo["Alto"]),
            ctrl.Rule(self.prob["Media"] & self.retraso["Severo"], self.riesgo["Alto"]),
            ctrl.Rule(self.prob["Alta"] & self.retraso["Sin retraso"], self.riesgo["Medio"]),
            ctrl.Rule(self.prob["Alta"] & self.retraso["Leve"], self.riesgo["Alto"]),
            ctrl.Rule(self.prob["Alta"] & self.retraso["Moderado"], self.riesgo["Alto"]),
            ctrl.Rule(self.prob["Alta"] & self.retraso["Severo"], self.riesgo["Alto"]),
        ]
        self.system = ctrl.ControlSystem(reglas)

    @staticmethod
    def mapear_pay(pay_0: float) -> float:
        """PAY_0 (-2..9) -> universo de retraso (0..9)."""
        return float(np.clip(pay_0, 0, 9))

    def evaluar(self, probabilidad: float, pay_0: float) -> dict:
        """Evalúa un caso y devuelve riesgo, nivel, recomendación y pertenencias."""
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["probabilidad"] = float(np.clip(probabilidad, 0, 1))
        sim.input["retraso"] = self.mapear_pay(pay_0)
        sim.compute()

        riesgo = float(sim.output["riesgo"])
        pertenencias = {
            nivel: float(fuzz.interp_membership(self.riesgo.universe, mf, riesgo))
            for nivel, mf in self._nivel_mf.items()
        }
        nivel = max(pertenencias, key=pertenencias.get)

        return {
            "probabilidad": round(float(probabilidad), 4),
            "pay_0": float(pay_0),
            "riesgo": round(riesgo, 2),
            "nivel": nivel,
            "recomendacion": RECOMENDACIONES[nivel],
            "pertenencias": pertenencias,
        }

    def evaluar_muchos(self, probabilidades, pay_0s) -> list[dict]:
        """Evalúa una colección de casos devolviendo una lista de resultados."""
        return [
            self.evaluar(float(p), float(q))
            for p, q in zip(probabilidades, pay_0s)
        ]

    def reglas(self) -> list[str]:
        """Representación legible de la base de reglas para el informe."""
        return [str(regla) for regla in self.system.rules]
