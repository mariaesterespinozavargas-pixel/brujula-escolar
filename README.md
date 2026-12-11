# Brújula Escolar

Panel en Streamlit de un proyecto de investigación escolar: un sistema de análisis de datos en
Python que estudia los factores asociados al riesgo de consumo de sustancias en estudiantes de
secundaria, para orientar la prevención.

## Qué contiene

| Sección | Fuente | Archivo |
|---|---|---|
| Datos reales | Encuesta anónima, solo cifras agregadas (grupos de 5 o más personas) | `data/processed/resumen_publico.json` |
| Datos simulados | Registros generados por computadora; **no son de estudiantes** | `data/simulado/` (creados por `src/simulacion.py`) |

La demostración simulada aplica el mismo método (índice de riesgo, árboles de decisión,
validación cruzada y prueba de control por permutación) para mostrar que, con datos suficientes,
el sistema encuentra patrones y permite comparar estrategias de prevención.

**Cantidad de datos simulados: 1 200.** Para reemplazarlos por datos reales, ver
[`docs/REEMPLAZAR_CON_DATOS_REALES.md`](docs/REEMPLAZAR_CON_DATOS_REALES.md).

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para volver a generar los datos simulados (tarda unos 3 minutos):

```bash
pip install -r requirements-analisis.txt
python src/simulacion.py
```

## Privacidad

Este repositorio no contiene respuestas individuales reales. `.gitignore` bloquea `data/raw/` y
cualquier archivo procesado que no sea el resumen público.
