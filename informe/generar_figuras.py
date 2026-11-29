"""Genera las figuras del informe y las diapositivas a partir de los CSV finales.

Uso:
    .\\.venv\\Scripts\\python.exe informe\\generar_figuras.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "informe" / "figuras"
PROC = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

# 1. Desbalance de clases
df = pd.read_csv(ROOT / "data" / "raw" / "credit_default.csv")
tasas = df["default"].value_counts(normalize=True).sort_index()
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(["Pago (0)", "Impago (1)"], tasas.values, color=["#4c78a8", "#e45756"])
for i, v in enumerate(tasas.values):
    ax.text(i, v + 0.01, f"{v:.2%}", ha="center")
ax.set_ylabel("Proporción")
ax.set_title("Distribución de la clase objetivo")
ax.set_ylim(0, 0.9)
fig.tight_layout()
fig.savefig(OUT / "desbalance.png", bbox_inches="tight")
plt.close(fig)

# 2. Riesgo según PAY_0
riesgo_pay = df.groupby("PAY_0")["default"].mean()
riesgo_pay = riesgo_pay.loc[[v for v in [-2, -1, 0, 1, 2, 3, 4, 5] if v in riesgo_pay.index]]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.bar(riesgo_pay.index.astype(str), riesgo_pay.values, color="#e45756")
ax.set_xlabel("PAY_0 (estado del pago del último mes)")
ax.set_ylabel("Tasa de impago")
ax.set_title("El historial de pago separa el riesgo")
fig.tight_layout()
fig.savefig(OUT / "pay0_riesgo.png", bbox_inches="tight")
plt.close(fig)

# 3. Comparación de métricas
resumen = pd.read_csv(PROC / "resumen_final.csv", index_col=0)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
resumen[["accuracy_test", "f1_test", "recall_test"]].plot(
    kind="bar", ax=ax, color=["#4c78a8", "#e45756", "#54a24b"]
)
ax.set_ylabel("Valor")
ax.set_title("Accuracy vs F1 vs Recall")
ax.legend(loc="lower right")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(OUT / "metricas_modelos.png", bbox_inches="tight")
plt.close(fig)

# 4. Convergencia del GA
conv = pd.read_csv(PROC / "ga_convergencia.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(conv["generacion"], conv["f1_medio"], marker="o", label="F1 medio")
ax.plot(conv["generacion"], conv["f1_mejor"], marker="s", label="Mejor F1")
ax.set_xlabel("Generación")
ax.set_ylabel("F1 (CV 3-fold)")
ax.set_title("Convergencia del algoritmo genético")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "convergencia_ga.png", bbox_inches="tight")
plt.close(fig)

# 5. Estratificación difusa final
niveles = pd.read_csv(PROC / "riesgo_final_por_nivel.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
barras = ax.bar(
    niveles["nivel"], niveles["tasa_impago"],
    color=["#54a24b", "#f2aa4c", "#e45756"],
)
for barra, n in zip(barras, niveles["n_casos"]):
    ax.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height() + 0.01,
        f"{barra.get_height():.1%}\n(n={n})",
        ha="center",
    )
ax.set_ylabel("Tasa de impago real")
ax.set_title("Riesgo difuso vs impago real (test)")
ax.set_ylim(0, 0.75)
fig.tight_layout()
fig.savefig(OUT / "riesgo_difuso.png", bbox_inches="tight")
plt.close(fig)

print("Figuras generadas en:", OUT.relative_to(ROOT))
for archivo in sorted(OUT.glob("*.png")):
    print(" -", archivo.name)
