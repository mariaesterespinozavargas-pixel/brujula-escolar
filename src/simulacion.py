"""
Brújula Escolar · Demostración con DATOS SIMULADOS
===================================================

Ninguna fila de este script viene de estudiantes reales. Los datos se generan
desde cero, usando solo los NOMBRES y las ESCALAS de las variables de la encuesta.

Qué demuestra:
    Que, con una cantidad suficiente de respuestas, el método del proyecto
    (índice de riesgo + árboles de decisión + validación cruzada + prueba de control)
    encuentra patrones y permite comparar estrategias de prevención.

Qué NO demuestra:
    Que esos patrones existan en el colegio. Las relaciones de la simulación
    se definieron a propósito (ver SUPUESTOS). Con datos reales hay que medirlas.

Cómo se usa:
    python src/simulacion.py
    -> data/simulado/datos_SIMULADOS.csv
    -> data/simulado/resultados_simulados.json   (lo lee app.py)

PARA EL FUTURO (datos reales):
    Lee docs/REEMPLAZAR_CON_DATOS_REALES.md antes de cambiar nada.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
# >>> CANTIDAD DE DATOS SIMULADOS <<<
# Se eligió con la curva de potencia de este mismo script (sección 3):
#   - con ~500 respuestas el método ya detecta el patrón en 9 de cada 10 simulaciones;
#   - desde 800 lo detecta en todas;
#   - se usan 1200 para tener margen y unas 250-300 respuestas por grupo (A, B, C),
#     de modo que los porcentajes por grupo sean estables.
# Para reemplazar por datos reales, ver docs/REEMPLAZAR_CON_DATOS_REALES.md
N_SIMULADO = 1200

# Tamaños de muestra que se prueban en la curva de potencia.
# 291 = cantidad de respuestas reales de la primera aplicación.
TAMANOS_CURVA = [100, 200, 291, 500, 800, 1200, 2000]
REPETICIONES_CURVA = 20     # simulaciones por tamaño
PERMUTACIONES_CURVA = 50    # prueba de control en cada simulación
PERMUTACIONES_FINAL = 200   # prueba de control del modelo final

SEMILLA = 42
ROTULO = "DATOS SIMULADOS - NO SON DE ESTUDIANTES REALES"

# Cortes del índice (1 a 4) para los niveles de riesgo. Decisión metodológica
# que debe revisarse con datos reales (ver documento de reemplazo).
CORTE_MEDIO = 1.75
CORTE_ALTO = 2.50

BASE = Path(__file__).resolve().parent.parent
SALIDA = BASE / "data" / "simulado"

# Variables predictoras: factores individuales, familiares, escolares y sociales.
# Los ítems del índice (pares, entorno, riesgo) NO entran como predictores,
# porque forman el objetivo: usarlos sería hacer trampa (fuga de información).
PREDICTORES = ["edad", "ausentismo", "bienest_1", "bienest_2", "familia_1", "familia_2",
               "clima_1", "clima_2", "act_deporte", "act_arte", "act_religioso",
               "act_voluntariado"]

NOMBRES = {
    "edad": "Edad", "ausentismo": "Ausentismo", "bienest_1": "Bienestar emocional",
    "bienest_2": "Autoestima", "familia_1": "Apoyo familiar", "familia_2": "Supervisión familiar",
    "clima_1": "Pertenencia al colegio", "clima_2": "Relación con docentes",
    "act_deporte": "Deporte", "act_arte": "Arte o música", "act_religioso": "Grupo religioso",
    "act_voluntariado": "Voluntariado",
}

# SUPUESTOS de la simulación: cuánto empuja cada factor el riesgo latente.
# Negativo = factor de protección. Son efectos moderados, del orden que reporta
# la literatura de prevención escolar; NO son resultados del colegio.
SUPUESTOS = {
    "familia_1": -0.40, "familia_2": -0.35, "clima_1": -0.30, "clima_2": -0.15,
    "bienest_1": -0.20, "bienest_2": -0.10, "actividades": -0.20,
    "ausentismo": +0.30, "edad": +0.25,
}
RUIDO_LATENTE = 1.0  # todo lo que la encuesta no mide


# ---------------------------------------------------------------------------
# 1. GENERAR DATOS
# ---------------------------------------------------------------------------
def _likert(rng, n, media):
    """Respuesta 1-4 con cierta tendencia hacia `media`."""
    return np.clip(np.rint(rng.normal(media, 0.85, n)), 1, 4).astype(int)


def _z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def generar(n: int, rng: np.random.Generator) -> pd.DataFrame:
    grupo = rng.choice(["A", "B", "C"], size=n, p=[0.44, 0.32, 0.24])
    edad_min = {"A": 12, "B": 14, "C": 16}
    edad = np.array([edad_min[g] + rng.integers(0, 3) for g in grupo])

    d = pd.DataFrame({
        "grupo": grupo, "edad": edad,
        "ausentismo": rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.18, 0.09, 0.05]),
        "bienest_1": _likert(rng, n, 3.0), "bienest_2": _likert(rng, n, 3.0),
        "familia_1": _likert(rng, n, 3.1), "familia_2": _likert(rng, n, 3.2),
        "clima_1": _likert(rng, n, 2.9), "clima_2": _likert(rng, n, 2.8),
        "act_deporte": rng.binomial(1, 0.45, n), "act_arte": rng.binomial(1, 0.25, n),
        "act_religioso": rng.binomial(1, 0.30, n), "act_voluntariado": rng.binomial(1, 0.10, n),
    })
    d["edad"] = np.clip(d["edad"], 12, 18)
    return d


def riesgo_latente(d: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    actividades = d[["act_deporte", "act_arte", "act_religioso", "act_voluntariado"]].sum(axis=1)
    z = sum(peso * _z(actividades if var == "actividades" else d[var])
            for var, peso in SUPUESTOS.items())
    return z + rng.normal(0, RUIDO_LATENTE, len(d))


def agregar_indice(d: pd.DataFrame, latente: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Crea los 4 ítems del índice (1-4) a partir del riesgo latente y calcula el nivel."""
    d = d.copy()
    for item, umbral in [("pares_1", 0.4), ("pares_2", 0.6), ("entorno_1", 0.3), ("riesgo_1", 0.7)]:
        valor = 1.6 + 0.55 * (latente - umbral * 0.5) + rng.normal(0, 0.6, len(d))
        d[item] = np.clip(np.rint(valor), 1, 4).astype(int)
    d["indice"] = d[["pares_1", "pares_2", "entorno_1", "riesgo_1"]].mean(axis=1).round(2)
    d["nivel"] = pd.cut(d["indice"], [0, CORTE_MEDIO, CORTE_ALTO, 5],
                        labels=["Bajo", "Medio", "Alto"], right=False).astype(str)
    return d


def simular(n: int, semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    d = generar(n, rng)
    return agregar_indice(d, riesgo_latente(d, rng), rng)


# ---------------------------------------------------------------------------
# 2. MÉTODO DEL PROYECTO (el mismo que con los datos reales)
# ---------------------------------------------------------------------------
def arbol():
    return DecisionTreeRegressor(max_depth=4, min_samples_leaf=15, random_state=SEMILLA)


def r2_cv(X, y, semilla=SEMILLA):
    kf = KFold(5, shuffle=True, random_state=semilla)
    return cross_val_score(arbol(), X, y, cv=kf, scoring="r2").mean()


def prueba_control(X, y, r2_real, n_perm, semilla=SEMILLA):
    """¿El R² del modelo supera al que se obtiene con el objetivo barajado al azar?"""
    rng = np.random.default_rng(semilla)
    nulos = np.array([r2_cv(X, rng.permutation(y)) for _ in range(n_perm)])
    p = (np.sum(nulos >= r2_real) + 1) / (n_perm + 1)
    return p, nulos


# ---------------------------------------------------------------------------
# 3. ¿CUÁNTOS DATOS HACEN FALTA? (curva de potencia)
# ---------------------------------------------------------------------------
def curva_potencia():
    filas = []
    for n in TAMANOS_CURVA:
        r2s, detectados = [], 0
        for rep in range(REPETICIONES_CURVA):
            d = simular(n, semilla=10_000 + n * 7 + rep)
            X, y = d[PREDICTORES], d["indice"].to_numpy()
            r2 = r2_cv(X, y, semilla=rep)
            p, _ = prueba_control(X, y, r2, PERMUTACIONES_CURVA, semilla=rep)
            r2s.append(r2)
            detectados += int(r2 > 0 and p < 0.05)
        filas.append({"n": n, "potencia": detectados / REPETICIONES_CURVA,
                      "r2_medio": float(np.mean(r2s)),
                      "r2_p10": float(np.percentile(r2s, 10)),
                      "r2_p90": float(np.percentile(r2s, 90))})
        print(f"  n = {n:>5}: potencia = {filas[-1]['potencia']:.0%}, R² medio = {filas[-1]['r2_medio']:+.3f}")
    return filas


# ---------------------------------------------------------------------------
# 4. ANÁLISIS COMPLETO CON N_SIMULADO
# ---------------------------------------------------------------------------
def porcentaje_alto(serie_nivel):
    return round(100 * float((serie_nivel == "Alto").mean()), 1)


def analisis_final(d: pd.DataFrame):
    X, y = d[PREDICTORES], d["indice"].to_numpy()

    # 4a. Regresión del índice: árbol vs línea base, con prueba de control
    kf = KFold(5, shuffle=True, random_state=SEMILLA)
    r2_base = cross_val_score(DummyRegressor(strategy="median"), X, y, cv=kf, scoring="r2").mean()
    r2_arbol = r2_cv(X, y)
    p, nulos = prueba_control(X, y, r2_arbol, PERMUTACIONES_FINAL)

    # 4b. Clasificación en niveles (Bajo / Medio / Alto)
    niveles = ["Bajo", "Medio", "Alto"]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                class_weight="balanced", random_state=SEMILLA, n_jobs=-1)
    pred = cross_val_predict(rf, X, d["nivel"], cv=skf)
    pred_base = cross_val_predict(DummyClassifier(strategy="stratified", random_state=SEMILLA),
                                  X, d["nivel"], cv=skf)
    matriz = confusion_matrix(d["nivel"], pred, labels=niveles)
    matriz_pct = (matriz / matriz.sum(axis=1, keepdims=True) * 100).round(1)

    # 4c. ¿Qué factores pesan más? (importancia por permutación, sobre el modelo ajustado)
    rf.fit(X, d["nivel"])
    imp = permutation_importance(rf, X, d["nivel"], n_repeats=15, random_state=SEMILLA,
                                 scoring="balanced_accuracy", n_jobs=-1)
    importancia = sorted(
        [{"variable": v, "nombre": NOMBRES[v], "importancia": round(float(m), 4),
          "sd": round(float(s), 4)}
         for v, m, s in zip(PREDICTORES, imp.importances_mean, imp.importances_std)],
        key=lambda r: r["importancia"], reverse=True)

    # 4d. Patrones descriptivos: % en riesgo alto según factores de protección
    act = d[["act_deporte", "act_arte", "act_religioso", "act_voluntariado"]].sum(axis=1)
    patrones = {
        "apoyo_familiar": [{"categoria": f"{k}", "pct_alto": porcentaje_alto(g["nivel"]), "n": len(g)}
                           for k, g in d.groupby("familia_1")],
        "pertenencia": [{"categoria": f"{k}", "pct_alto": porcentaje_alto(g["nivel"]), "n": len(g)}
                        for k, g in d.groupby("clima_1")],
        "actividades": [{"categoria": lab, "pct_alto": porcentaje_alto(d.loc[m, "nivel"]), "n": int(m.sum())}
                        for lab, m in [("Ninguna", act == 0), ("Una", act == 1), ("Dos o más", act >= 2)]],
    }

    # 4e. Escenarios de prevención (a nivel de grupo, nunca de un estudiante)
    # Modelo sin pesos de clase: así el % promedio predicho coincide con la proporción
    # observada (con class_weight="balanced" las probabilidades de "Alto" se inflan).
    rf_prob = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                     random_state=SEMILLA, n_jobs=-1).fit(X, d["nivel"])

    def escenario(cambios):
        dd = d[PREDICTORES].copy()
        for var, delta in cambios.items():
            if var == "actividad_extra":
                sin = dd[["act_deporte", "act_arte", "act_religioso", "act_voluntariado"]].sum(axis=1) == 0
                dd.loc[sin, "act_deporte"] = 1
            else:
                dd[var] = np.clip(dd[var] + delta, 1, 4)
        p_alto = rf_prob.predict_proba(dd)[:, list(rf_prob.classes_).index("Alto")]
        return {g: round(100 * float(p_alto[(d["grupo"] == g).to_numpy()].mean()), 1) for g in "ABC"} | \
               {"Total": round(100 * float(p_alto.mean()), 1)}

    escenarios = [
        {"nombre": "Situación actual", "descripcion": "Sin cambios", "pct": escenario({})},
        {"nombre": "Talleres para familias", "descripcion": "Apoyo y supervisión familiar +1 punto",
         "pct": escenario({"familia_1": 1, "familia_2": 1})},
        {"nombre": "Clima escolar", "descripcion": "Pertenencia y relación con docentes +1 punto",
         "pct": escenario({"clima_1": 1, "clima_2": 1})},
        {"nombre": "Actividades extracurriculares", "descripcion": "Quien no participa en nada, se suma a una",
         "pct": escenario({"actividad_extra": 1})},
        {"nombre": "Estrategia combinada", "descripcion": "Las tres medidas a la vez",
         "pct": escenario({"familia_1": 1, "familia_2": 1, "clima_1": 1, "clima_2": 1, "actividad_extra": 1})},
    ]

    distribucion = {g: {niv: int(((d["grupo"] == g) & (d["nivel"] == niv)).sum()) for niv in niveles}
                    for g in "ABC"}

    return {
        "regresion": {"r2_linea_base": round(float(r2_base), 3), "r2_arbol": round(float(r2_arbol), 3),
                      "r2_control_medio": round(float(nulos.mean()), 3),
                      "r2_control_max": round(float(nulos.max()), 3),
                      "p_control": round(float(p), 4), "permutaciones": PERMUTACIONES_FINAL},
        "clasificacion": {
            "modelo": "Bosque aleatorio (300 árboles), validación cruzada estratificada de 5 pliegues",
            "exactitud_balanceada": round(float(balanced_accuracy_score(d["nivel"], pred)), 3),
            "exactitud_balanceada_azar": round(float(balanced_accuracy_score(d["nivel"], pred_base)), 3),
            "niveles": niveles, "matriz_pct": matriz_pct.tolist(), "matriz_n": matriz.tolist()},
        "importancia": importancia,
        "patrones": patrones,
        "escenarios": escenarios,
        "distribucion_niveles": distribucion,
    }


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    print(ROTULO)
    print("Curva de potencia (puede tardar un par de minutos)...")
    curva = curva_potencia()

    d = simular(N_SIMULADO, semilla=SEMILLA)
    print(f"Análisis final con n = {N_SIMULADO}...")
    final = analisis_final(d)

    columnas = ["grupo"] + PREDICTORES + ["pares_1", "pares_2", "entorno_1", "riesgo_1", "indice", "nivel"]
    d[columnas].to_csv(SALIDA / "datos_SIMULADOS.csv", index=False)

    resultado = {
        "rotulo": ROTULO,
        "n_simulado": N_SIMULADO,
        "n_real_actual": 291,
        "semilla": SEMILLA,
        "cortes": {"medio": CORTE_MEDIO, "alto": CORTE_ALTO},
        "supuestos": {NOMBRES.get(k, "Actividades (cantidad)"): v for k, v in SUPUESTOS.items()},
        "curva_potencia": curva,
        **final,
    }
    (SALIDA / "resultados_simulados.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    r = final["regresion"]
    print(f"R² árbol = {r['r2_arbol']:+.3f} (línea base {r['r2_linea_base']:+.3f}), p control = {r['p_control']}")
    print(f"Exactitud balanceada = {final['clasificacion']['exactitud_balanceada']:.3f} "
          f"(azar {final['clasificacion']['exactitud_balanceada_azar']:.3f})")
    print("Listo: data/simulado/")


if __name__ == "__main__":
    main()
