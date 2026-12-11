# Cómo reemplazar los datos simulados por datos reales

> Nota para mi yo del futuro. La sección **Demostración** del panel usa hoy
> **1 200 respuestas simuladas** por escenario (`N_SIMULADO = 1200` en `src/simulacion.py`).
> Este documento explica de dónde sale esa cifra y qué hacer cuando haya
> suficientes respuestas reales.

## 1. Por qué 1 200

`src/simulacion.py` simula dos escenarios con los mismos factores; solo cambia el ruido:

- **Optimista** (poco ruido): la encuesta capta bien el riesgo. Es el que muestra un modelo
  preciso en el panel: regresión logística con **80 % de acierto** en Bajo / Medio / Alto
  (al azar: 34 %), **85 %** de los casos de riesgo alto detectados y R² = 0,78 al predecir el índice.
- **Prudente** (mucho ruido): efectos pequeños, parecido a lo que mostraron los 291 datos reales.
  **Este es el que se usa para decidir cuántos datos reales hacen falta.**

Curva del escenario prudente (20 simulaciones por tamaño):

| Respuestas (n) | Detecta el patrón | R² del mejor modelo |
|---:|---:|---:|
| 100 | 10 % | −0,14 |
| 200 | 35 % | −0,04 |
| **291 (datos reales actuales)** | 75 % | +0,03 |
| **500 (mínimo)** | 100 % | +0,07 |
| 800 | 100 % | +0,08 |
| **1 200 (recomendado)** | 100 % | +0,10 |
| 2 000 | 100 % | +0,10 |

- **Mínimo: 500 respuestas.** Desde ahí el patrón se detecta en al menos 8 de cada 10 muestras.
- **Recomendado: 1 200 respuestas.** Es la primera cantidad con la que el modelo llega al 90 % de su
  precisión máxima, y deja entre 250 y 300 respuestas por grupo (A, B, C).

**Lo que hay que tener claro:** la cantidad de datos hace que el resultado sea **estable y confiable**,
pero no hace que el modelo sea preciso. La precisión depende de cuánto capta la encuesta. Si los datos
reales se parecen al escenario prudente, con 1 200 respuestas el modelo encontrará el patrón, pero
será poco preciso (R² ≈ 0,10). Para acercarse al escenario optimista habría que mejorar las preguntas
(más ítems por dimensión, menos error de medición).

## 2. Pasos para usar datos reales

1. **Reunir las respuestas.** Aplicar las encuestas A, B y C hasta llegar al menos a 500
   respuestas válidas (ideal: 1 200, posiblemente en varios colegios o varias aplicaciones).
2. **Anonimizar y guardar en local.** El archivo va en `data/raw/` en la computadora.
   `.gitignore` ya impide subirlo. **Nunca** subir respuestas individuales a GitHub ni a la nube.
3. **Usar los mismos nombres de columna** que `data/simulado/datos_SIMULADOS_optimista.csv`:
   `grupo, edad, ausentismo, bienest_1, bienest_2, familia_1, familia_2, clima_1, clima_2,
   act_deporte, act_arte, act_religioso, act_voluntariado, pares_1, pares_2, entorno_1, riesgo_1`.
   El índice y el nivel se calculan solos.
4. **Cambiar la fuente en `src/simulacion.py`.** En `main()`, reemplazar
   `d = simular(N_SIMULADO, SEMILLA, esc)` por la lectura del CSV real (`d = pd.read_csv(...)`) y calcular
   `indice` y `nivel` con la misma fórmula. Saltar la curva (es solo para la simulación) y usar `analisis(d)`, que compara
   árbol, regresión, gradient boosting y bosque aleatorio con la prueba de control.
5. **Revisar los cortes de nivel** (`CORTE_MEDIO = 1.75`, `CORTE_ALTO = 2.50`). Son una decisión
   metodológica: hay que justificarla con los datos reales y anotarla en el registro de decisiones.
6. **Exportar solo cifras agregadas** a un JSON nuevo (por ejemplo `data/processed/resultados_reales.json`),
   ocultando cualquier grupo con menos de 5 personas.
7. **Actualizar el panel.** En `app.py`, apuntar la sección a ese JSON y quitar el sello
   "Datos simulados" solo de esa sección.
8. **Leer los resultados con cuidado.** Con datos reales el modelo muestra **asociaciones**, no causas.
   Los escenarios de prevención son estimaciones; para saber si una medida funciona hay que
   evaluarla antes y después de aplicarla.
