# Brújula Escolar

Panel en Streamlit de un proyecto de investigación escolar: un sistema de análisis de datos en
Python que estudia los factores asociados al riesgo de consumo de sustancias en estudiantes de
secundaria, para orientar la prevención.

## Qué contiene

| Sección | Fuente | Archivo |
|---|---|---|
| Datos reales | Encuesta anónima, solo cifras agregadas (grupos de 5 o más personas) | `data/processed/resumen_publico.json` |
| Datos simulados | Registros generados por computadora; **no son de estudiantes** | `data/simulado/` (creados por `src/simulacion.py`) |

La demostración simulada compara modelos (árbol de decisión, regresión lineal y logística, gradient
boosting y bosque aleatorio) con validación cruzada y prueba de control. Tiene dos escenarios:
**optimista** (modelo preciso: 80 % de acierto en el nivel de riesgo) y **prudente** (efectos
pequeños, usado para calcular cuántos datos reales hacen falta).

**Cantidad de datos simulados: 1 200. Datos reales necesarios: mínimo 500, recomendado 1 200.** Para reemplazarlos por datos reales, ver
[`docs/REEMPLAZAR_CON_DATOS_REALES.md`](docs/REEMPLAZAR_CON_DATOS_REALES.md).

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para volver a generar los datos simulados (tarda unos 10 minutos):

```bash
pip install -r requirements-analisis.txt
python src/simulacion.py
python src/dibujar_arbol.py   # diagramas del árbol de decisión
```

## Privacidad

Este repositorio no contiene respuestas individuales reales. `.gitignore` bloquea `data/raw/` y
cualquier archivo procesado que no sea el resumen público.
