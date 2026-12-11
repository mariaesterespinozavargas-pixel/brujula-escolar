# Cómo reemplazar los datos simulados por datos reales

> Nota para mi yo del futuro. La sección **Demostración** del panel usa hoy
> **1 200 respuestas simuladas** (`N_SIMULADO = 1200` en `src/simulacion.py`).
> Este documento explica de dónde sale esa cifra y qué hacer cuando haya
> suficientes respuestas reales.

## 1. Por qué 1 200

La curva de potencia de `src/simulacion.py` repite la simulación 20 veces para cada
tamaño de muestra y cuenta en cuántas el método detecta el patrón
(árbol de decisión con R² > 0 y prueba de control con p < 0,05):

| Respuestas (n) | Detecta el patrón | R² medio |
|---:|---:|---:|
| 100 | 20 % | −0,13 |
| 200 | 45 % | −0,02 |
| **291 (datos reales actuales)** | **55 %** | +0,02 |
| 500 | 90 % | +0,06 |
| 800 | 100 % | +0,09 |
| **1 200 (usado en la demo)** | 100 % | +0,11 |
| 2 000 | 100 % | +0,12 |

- **Mínimo recomendado: unas 500 respuestas** (potencia ≥ 80 %).
- **Ideal: unas 1 200**, para tener entre 250 y 300 respuestas por grupo (A, B, C) y que los
  porcentajes por grupo sean estables.

Estas cifras dependen de los **supuestos** de la simulación (efectos moderados, ver
`SUPUESTOS` en el script). Si los efectos reales son más pequeños, harán falta más respuestas.
20 repeticiones por tamaño dan una estimación aproximada; para un informe final conviene subir
`REPETICIONES_CURVA` a 100.

## 2. Pasos para usar datos reales

1. **Reunir las respuestas.** Aplicar las encuestas A, B y C hasta llegar al menos a 500
   respuestas válidas (ideal: 1 200, posiblemente en varios colegios o varias aplicaciones).
2. **Anonimizar y guardar en local.** El archivo va en `data/raw/` en la computadora.
   `.gitignore` ya impide subirlo. **Nunca** subir respuestas individuales a GitHub ni a la nube.
3. **Usar los mismos nombres de columna** que `data/simulado/datos_SIMULADOS.csv`:
   `grupo, edad, ausentismo, bienest_1, bienest_2, familia_1, familia_2, clima_1, clima_2,
   act_deporte, act_arte, act_religioso, act_voluntariado, pares_1, pares_2, entorno_1, riesgo_1`.
   El índice y el nivel se calculan solos.
4. **Cambiar la fuente en `src/simulacion.py`.** En `main()`, reemplazar
   `d = simular(N_SIMULADO, semilla=SEMILLA)` por la lectura del CSV real y calcular
   `indice` y `nivel` con la misma fórmula. Saltar la curva de potencia (es solo para la simulación).
5. **Revisar los cortes de nivel** (`CORTE_MEDIO = 1.75`, `CORTE_ALTO = 2.50`). Son una decisión
   metodológica: hay que justificarla con los datos reales y anotarla en el registro de decisiones.
6. **Exportar solo cifras agregadas** a un JSON nuevo (por ejemplo `data/processed/resultados_reales.json`),
   ocultando cualquier grupo con menos de 5 personas.
7. **Actualizar el panel.** En `app.py`, apuntar la sección a ese JSON y quitar el sello
   "Datos simulados" solo de esa sección.
8. **Leer los resultados con cuidado.** Con datos reales el modelo muestra **asociaciones**, no causas.
   Los escenarios de prevención son estimaciones; para saber si una medida funciona hay que
   evaluarla antes y después de aplicarla.
