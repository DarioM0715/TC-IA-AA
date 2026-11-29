"""Módulo 3: optimización con algoritmo genético para selección de características.

Un individuo es una máscara binaria de longitud 23 (una bit por variable).
La función de aptitud (*fitness*) es el F1 medio en validación cruzada
estratificada de 3 pliegues sobre el conjunto de entrenamiento.

Se usa 3 pliegues durante la búsqueda para que sea computable y se reserva
la validación cruzada de 5 pliegues para la comparación final (notebook 04).
El conjunto de test no se toca durante la evolución.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.pipeline import RANDOM_STATE, make_pipeline

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


class FeatureSelectorGA:
    """Selección de características con DEAP."""

    def __init__(
        self,
        population_size: int = 20,
        generations: int = 8,
        cx_prob: float = 0.7,
        mut_prob: float = 0.2,
        indpb: float = 0.1,
        cv_splits: int = 3,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.indpb = indpb
        self.cv_splits = cv_splits
        self.random_state = random_state
        self.logbook = None
        self.best_individual = None
        self.best_columns_ = None
        self.best_fitness_ = None

    def _make_estimator(self) -> LogisticRegression:
        return LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=self.random_state,
        )

    def _evaluate(self, individual, X: pd.DataFrame, y: pd.Series):
        mask = np.asarray(individual, dtype=bool)
        if not mask.any():
            return (0.0,)  # penalización: un individuo sin variables no predice

        columnas = list(X.columns[mask])
        pipeline = make_pipeline(self._make_estimator(), columns=columnas)
        cv = StratifiedKFold(
            n_splits=self.cv_splits, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(
            pipeline, X[columnas], y, cv=cv, scoring="f1", n_jobs=1
        )
        return (float(scores.mean()),)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureSelectorGA":
        random.seed(self.random_state)
        np.random.seed(self.random_state)

        toolbox = base.Toolbox()
        toolbox.register("attr_bool", random.randint, 0, 1)
        toolbox.register(
            "individual",
            tools.initRepeat,
            creator.Individual,
            toolbox.attr_bool,
            n=X.shape[1],
        )
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self._evaluate, X=X, y=y)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutFlipBit, indpb=self.indpb)
        toolbox.register("select", tools.selTournament, tournsize=3)

        population = toolbox.population(n=self.population_size)
        hall_of_fame = tools.HallOfFame(1)

        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("avg", np.mean)
        stats.register("max", np.max)

        _, logbook = algorithms.eaSimple(
            population,
            toolbox,
            cxpb=self.cx_prob,
            mutpb=self.mut_prob,
            ngen=self.generations,
            stats=stats,
            halloffame=hall_of_fame,
            verbose=False,
        )
        self.logbook = logbook

        mejor = hall_of_fame[0]
        self.best_individual = list(mejor)
        self.best_fitness_ = float(mejor.fitness.values[0])
        self.best_columns_ = list(X.columns[np.asarray(mejor, dtype=bool)])
        return self

    def best_pipeline(self):
        """Pipeline ajustable con las columnas seleccionadas por el GA."""
        return make_pipeline(self._make_estimator(), columns=self.best_columns_)

    def convergence(self) -> pd.DataFrame:
        """Tabla generación → F1 medio y F1 máximo."""
        return pd.DataFrame(
            [
                {
                    "generacion": entry["gen"],
                    "f1_medio": entry["avg"],
                    "f1_mejor": entry["max"],
                }
                for entry in self.logbook
            ]
        ).set_index("generacion")
