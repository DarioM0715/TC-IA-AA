# TC-IA-AA — Sistema inteligente de soporte a la decisión de riesgo de impago

Trabajo de Curso de la asignatura **Inteligencia Artificial y Aprendizaje Automático**  
Universidad de las Ciencias Informáticas · Departamento de Inteligencia Computacional

**Repositorio:** https://github.com/DarioM0715/TC-IA-AA.git  
*Debe figurar en la primera página del informe PDF (exigencia del PDF de orientaciones).*

## Objetivo

Desarrollar un sistema que integre las tres áreas del curso en un único problema real:

1. **Módulo 1 — ML:** pipeline de clasificación para predecir impago de tarjeta de crédito.
2. **Módulo 2 — Incertidumbre:** sistema de lógica difusa que traduce la probabilidad del ML en nivel de riesgo y recomendación explicable.
3. **Módulo 3 — Optimización:** algoritmo genético que mejora el pipeline del Módulo 1 (selección de características e hiperparámetros) usando F1 como *fitness*.

La salida final no es solo una etiqueta: es una **decisión con explicación**.

## Decisiones de diseño acordadas

| Elemento | Decisión | Justificación |
|---|---|---|
| Dominio | Finanzas — riesgo de impago | Clase desbalanceada y decisión crítica; conecta directamente con la pregunta de reflexión del PDF |
| Dataset | UCI *Default of Credit Card Clients* (ID 350) | Público, 30 000 registros, 23 variables, licencia CC BY 4.0 |
| Módulo 2 | Lógica difusa (`scikit-fuzzy`) | Convierte una probabilidad en un concepto lingüístico interpretable |
| Módulo 3 | Algoritmo genético (`DEAP`) | Optimiza features/hiperparámetros con `fitness = F1` en validación cruzada |
| Entregable de código | Notebooks + módulos en `src/` | Permite documentar el aprendizaje paso a paso y reutilizar código |

## Dataset y citación

> Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

- Licencia: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Variable objetivo: `default` (1 = impago en el siguiente mes, 0 = pago correcto).
- Los datos **no se versionan**: se descargan desde UCI y se guardan en `data/raw/credit_default.csv` mediante `src/data_loader.py`.

## Hallazgos del EDA (`notebooks/01_eda.ipynb`)

- Forma: `(30000, 23)`, sin valores faltantes, 23 variables numéricas.
- Clase objetivo: 23 364 pagos (77,88 %) y 6 636 impagos (22,12 %).
- Clasificador trivial «siempre predecir pago»: **accuracy 77,88 % pero recall 0 % para impago**. Evidencia directa para la reflexión del informe.
- `PAY_0`: tasa de impago del **12,8 %** en pago puntual (`0`) frente a **69,1 %** con dos meses de retraso y ∼76 % con tres o más.
- `BILL_AMT1..6` presentan valores negativos (saldo a favor del cliente): ~590–688 por columna. No se eliminan sin justificación.
- 35 filas duplicadas. Se documentan y se conservan de momento para no perder información sin criterio experto.
- División **80/20 estratificada**, `random_state=42`: 24 000 train / 6 000 test, ambos con 22,12 % de impago.

## Hallazgos del Módulo 1 (`notebooks/02_modelado_ml.ipynb`)

- Preprocesador: 14 variables numéricas (mediana + `StandardScaler`) y 9 categóricas (moda + `OneHotEncoder`), **dentro** del `Pipeline` → sin fuga de datos en la validación cruzada.
- Validación cruzada `StratifiedKFold(5)` sobre train:

| Modelo | Accuracy | Precision | Recall | **F1** | ROC-AUC | **AUC-PR** |
|---|---:|---:|---:|---:|---:|---:|
| Regresión logística (`balanced`) | 0.775 | 0.493 | 0.580 | **0.533** | 0.769 | **0.542** |
| Random Forest (`balanced_subsample`) | 0.817 | 0.663 | 0.355 | 0.462 | 0.773 | 0.541 |
| Dummy (siempre pago) | 0.779 | 0.000 | 0.000 | 0.000 | 0.500 | 0.221 |

- **Paradoja clave para el informe:** el Random Forest gana en *accuracy* (0.817) pero pierde en F1 (0.462) porque deja escapar muchos impagos. La regresión logística detecta el 58 % de los impagos en CV.
- Elección por **F1 de validación cruzada** (no por test): **Regresión logística**.
- En test intacto: F1 = 0.519, recall = 0.553, precision = 0.489, AUC-PR = 0.524 (baseline = 0.221).
- Artefactos: `models/mejor_modelo_ml.joblib`, `data/processed/cv_resultados_m1.csv`, `data/processed/test_resultados_m1.csv`.
- El `UndefinedMetricWarning` del modelo Dummy es esperado: nunca predice la clase positiva, así que su precisión se define como 0.

## Hallazgos del Módulo 2 (`notebooks/03_incertidumbre.ipynb`)

- Sistema difuso con 2 entradas (`P(impago)` y `PAY_0`), 12 reglas expertas y salida defuzzificada `riesgo` 0–100.
- Casos ilustrativos reales del test:

| Caso | P(impago) | PAY_0 | Riesgo | Nivel |
|---|---:|---:|---:|---|
| Bajo | 0.213 | −2 | 18.0 | Bajo → aprobar |
| Medio con historial malo | 0.524 | 2 | 80.8 | **Alto** → revisión humana |
| Alto | 0.940 | 4 | 82.0 | Alto → revisión humana |

- El segundo caso muestra la aportación del conocimiento experto: una probabilidad «media» se eleva a riesgo Alto por el historial de pagos.
- Muestra de 400 casos del test: **Bajo** 319 casos con 12,9 % de impago; **Medio** 24 con 33,3 %; **Alto** 57 con **66,7 %**. El difuso estratifica el riesgo de forma útil.
- Artefactos: `models/modulo_difuso.joblib` y `data/processed/salidas_difuso_muestra.csv`.
- Nota técnica: `scikit-fuzzy 0.5.x` expone las funciones de pertenencia en `variable.terms[etiqueta].mf` y requiere `networkx`.

## Hallazgos del Módulo 3 (`notebooks/04_optimizacion.ipynb`)

- Individuo: máscara binaria de 23 bits. Fitness: F1 medio en CV estratificada de 3 pliegues sobre train.
- Configuración: población 20, 8 generaciones, torneo, cruce de dos puntos, mutación por bit, semilla 42.
- Convergencia: F1 medio de 0.4864 (gen 0) a 0.5352 (gen 8); mejor individuo 0.5358.
- Seleccionó **14 de 23 variables**: `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2`–`PAY_5`, `BILL_AMT2`, `BILL_AMT6`, `PAY_AMT1`, `PAY_AMT3`–`PAY_AMT5`.
- Descartó: `LIMIT_BAL`, `AGE`, `PAY_6`, `BILL_AMT1`, `BILL_AMT3`–`BILL_AMT5`, `PAY_AMT2`, `PAY_AMT6`.
- Comparación con el mismo `StratifiedKFold(5)`: F1 baseline 0.5327 vs GA 0.5344 (**+0.0017**).
- En test intacto: F1 0.519 (baseline) vs 0.518 (GA), accuracy 0.774 vs 0.776, AUC-PR 0.524 vs 0.521. **Conclusión honesta:** no hay una mejora sustancial, pero se eliminan 9 variables sin perder rendimiento: modelo más simple y explicable.
- Integración tras la optimización: nivel Alto → 52 casos con **69,2 %** de impago (baseline: 66,7 %); nivel Bajo → 320 casos con 12,8 %.
- Artefactos: `models/modelo_optimizado_ga.joblib`, `data/processed/ga_convergencia.csv`, `data/processed/integracion_m1_m2_m3.csv`.

## Integración final (`notebooks/05_integracion.ipynb`)

- Cadena completa ejecutada sobre los 6 000 casos de test: 4 631 **Bajo** (13,82 % de impago), 432 **Medio** (28,24 %) y 937 **Alto** (60,30 %).
- Tabla comparativa final (`data/processed/resumen_final.csv`): Dummy accuracy 0.779 / F1 0.000; Random Forest 0.815 / 0.455; Regresión logística 0.774 / 0.519; GA 0.776 / 0.518.
- La respuesta a la pregunta de reflexión del PDF está redactada en la sección 3 del notebook e incluida en **Conclusiones** del informe.
- Tablas para el informe: `resumen_final.csv`, `riesgo_final_por_nivel.csv`, `cadena_decision_ejemplos.csv` en `data/processed/`.
- Entregables LaTeX listos: `informe/main.tex` (artículo, 8–12 páginas) e `informe/presentacion.tex` (Beamer, 15 min + 5 min de preguntas).
- Pendiente únicamente: compilar los PDFs (requiere LaTeX) y hacer `git push` del repositorio público.

## Estructura del repositorio

```text
TC-IA-AA/
├── notebooks/
│   ├── 01_eda.ipynb              # exploración, desbalance, limpieza
│   ├── 02_modelado_ml.ipynb      # Módulo 1: pipeline + 2 modelos + validación cruzada
│   ├── 03_incertidumbre.ipynb    # Módulo 2: sistema difuso
│   ├── 04_optimizacion.ipynb     # Módulo 3: algoritmo genético
│   └── 05_integracion.ipynb      # cadena completa + experimentos + reflexión
├── src/
│   ├── data_loader.py            # descarga/carga y normalización del dataset
│   ├── pipeline.py               # preprocesamiento y modelos
│   ├── fuzzy_module.py           # razonamiento difuso
│   └── ga_module.py              # optimización (se añadirá)
├── data/raw/                     # CSV generado, ignorado por Git
├── informe/                      # LaTeX del artículo científico
├── requirements.txt
└── README.md
```

## Puesta en marcha

El proyecto usa el entorno virtual `.venv` (contiene todas las dependencias, incluido `networkx`, requerido por `scikit-fuzzy 0.5.x`).

```powershell
cd "C:\Users\Admin\Desktop\Proyectos\Trabajo Curso IA\TC-IA-AA"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --disable-pip-version-check
.\.venv\Scripts\python.exe -c "import numpy, pandas, sklearn, skfuzzy, networkx, deap, ucimlrepo, notebook; print('Entorno listo')"
.\.venv\Scripts\python.exe src/data_loader.py

# Registrar el venv como kernel de Jupyter (una sola vez)
.\.venv\Scripts\python.exe -m ipykernel install --user --name tc-ia-aa --display-name "Python (TC-IA-AA venv)"
jupyter notebook
```

En Jupyter, seleccionar el kernel **Python (TC-IA-AA venv)**. Los notebooks ya guardan ese kernel en sus metadatos. Abrirlos **en orden numérico**.

## Compilación de los PDFs

El entorno actual no tenía compilador LaTeX. Instalar MiKTeX (el usuario ejecuta estos comandos):

```powershell
winget install --id MiKTeX.MiKTeX -e --accept-source-agreements --accept-package-agreements
initexmf --set-config-value [MPM]AutoInstall=1
```

Cerrar y abrir una terminal nueva, y desde la carpeta del proyecto:

```powershell
cd informe
.\compilar.bat
```

> En PowerShell debes escribir `.\compilar.bat` (con el punto y la barra). Si escribes solo `compilar.bat`, PowerShell no lo encuentra aunque estés en esa carpeta.

El script regenera las figuras y compila `main.pdf` (informe) y `presentacion.pdf` (diapositivas). Salida verificada: **10 páginas** en el informe y **16 *frames*** en la presentación. Si se prefiere compilar a mano:

```powershell
cd informe
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode presentacion.tex
pdflatex -interaction=nonstopmode presentacion.tex
```

## Hoja de ruta

- [x] Leer `orientaciones_TC.pdf` y extraer requisitos
- [x] Elegir dominio, dataset y opciones de los módulos 2 y 3
- [x] Crear `requirements.txt` y estructura base
- [x] Descargar dataset y hacer EDA (`01_eda.ipynb`)
- [x] Módulo 1: preprocesamiento, dos modelos y validación cruzada (`02_modelado_ml.ipynb`)
- [x] Módulo 2: sistema difuso (`03_incertidumbre.ipynb`)
- [x] Módulo 3: algoritmo genético (`04_optimizacion.ipynb`)
- [x] Integración y experimentos comparativos (`05_integracion.ipynb`)
- [x] Informe técnico en LaTeX (`informe/main.tex`, artículo de 8–12 páginas)
- [x] Diapositivas Beamer (`informe/presentacion.tex`, 15 min + 5 min de preguntas)
- [ ] Hacer público el repositorio y pegar el enlace en la primera página del PDF

## Cómo se logra la integración (criterio del 15 %)

```text
Dataset ──> [M1: Pipeline ML] ──P(impago)──> [M2: Difuso] ──> Decisión + explicación
                ↑                                  │
                └── [M3: GA ajusta features/hiperparámetros] ┘
```

- El **M3 mejora al M1** y se re-entrena.
- El **M2 interpreta al M1** y produce una recomendación.
- La **decisión final** usa ambos, y se compara frente a un baselineAccuracy-only.

## Ética y autoría

El PDF exige declarar explícitamente el uso de asistentes de IA. En el informe se indicará qué herramientas se usaron y con qué propósito (depuración de código, sugerencias de redacción y apoyo didáctico), manteniendo el código y el análisis final como trabajo propio del equipo. El estudiante es responsable al 100 % de la exactitud técnica del contenido entregado.
