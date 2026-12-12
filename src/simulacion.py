"""
Brújula Escolar · Demostración con DATOS SIMULADOS
===================================================

Ninguna fila de este script viene de estudiantes reales. Los datos se generan
desde cero, usando solo los NOMBRES y las ESCALAS de las variables de la encuesta.

Dos escenarios simulados:
    - "optimista": la encuesta capta bien los factores de riesgo (poco ruido).
      Muestra lo que el sistema puede hacer: un modelo preciso.
    - "prudente": efectos pequeños y mucho ruido, parecido a lo que mostraron los
      datos reales. Se usa para calcular CUÁNTOS DATOS REALES hacen falta.

Qué demuestra:
    Que, con datos suficientes, el método encuentra patrones, predice el nivel de
    riesgo y permite comparar estrategias de prevención.
Qué NO demuestra:
    Que esos patrones existan en el colegio. Las relaciones se definieron a propósito.

Uso:
    python src/simulacion.py        (tarda unos 8-10 minutos)
    -> data/simulado/datos_SIMULADOS_<escenario>.csv
    -> data/simulado/resultados_simulados.json   (lo lee app.py)

PARA EL FUTURO (datos reales): docs/REEMPLAZAR_CON_DATOS_REALES.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
# >>> CANTIDAD DE DATOS SIMULADOS <<<
# 1200 respuestas: más que el mínimo que calcula la curva de la sección 3, con
# 250-300 respuestas por grupo (A, B, C) para que los porcentajes por grupo sean estables.
# Para reemplazar por datos reales: docs/REEMPLAZAR_CON_DATOS_REALES.md
N_SIMULADO = 1200
N_REAL_ACTUAL = 291  # respuestas reales de la primera aplicación

TAMANOS_CURVA = [100, 200, 291, 500, 800, 1200, 2000]
REPETICIONES_CURVA = 20
PERMUTACIONES_CURVA = 50
PERMUTACIONES_FINAL = 100
POTENCIA_OBJETIVO = 0.80   # detectar el patrón en al menos 8 de cada 10 muestras
PRECISION_OBJETIVO = 0.90  # alcanzar el 90 % de la precisión máxima del modelo

SEMILLA = 42
ROTULO = "DATOS SIMULADOS - NO SON DE ESTUDIANTES REALES"
CORTE_MEDIO, CORTE_ALTO = 1.75, 2.50   # cortes del índice (1-4) para Bajo / Medio / Alto

ESCENARIOS = {
    "optimista": {
        "titulo": "Optimista: la encuesta capta bien el riesgo",
        "ruido_latente": 0.30,  # poco de lo que influye queda fuera de la encuesta
        "ruido_item": 0.22,     # preguntas claras, poco error de medición
    },
    "prudente": {
        # Calibrado para parecerse a lo observado con los datos reales: con 291
        # respuestas el modelo apenas encontraba señal. Es la suposición prudente
        # para planificar cuántos datos reales hacen falta.
        "titulo": "Prudente: efectos pequeños, como sugieren los datos reales",
        "ruido_latente": 2.00,
        "ruido_item": 0.60,
    },
}

BASE = Path(__file__).resolve().parent.parent
SALIDA = BASE / "data" / "simulado"

# Los ítems del índice (pares, entorno, riesgo) NO son predictores: forman el
# objetivo, y usarlos sería fuga de información.
PREDICTORES = ["edad", "ausentismo", "bienest_1", "bienest_2", "familia_1", "familia_2",
               "clima_1", "clima_2", "act_deporte", "act_arte", "act_religioso",
               "act_voluntariado"]
ACTIVIDADES = ["act_deporte", "act_arte", "act_religioso", "act_voluntariado"]
NOMBRES = {
    "edad": "Edad", "ausentismo": "Ausentismo", "bienest_1": "Bienestar emocional",
    "bienest_2": "Autoestima", "familia_1": "Apoyo familiar", "familia_2": "Supervisión familiar",
    "clima_1": "Pertenencia al colegio", "clima_2": "Relación con docentes",
    "act_deporte": "Deporte", "act_arte": "Arte o música", "act_religioso": "Grupo religioso",
    "act_voluntariado": "Voluntariado", "actividades": "Actividades (cantidad)",
}

# Peso de cada factor en el riesgo (escala estandarizada). Negativo = protección.
# Son supuestos, iguales en los dos escenarios; lo que cambia es el ruido.
SUPUESTOS = {
    "familia_1": -0.40, "familia_2": -0.35, "clima_1": -0.30, "clima_2": -0.15,
    "bienest_1": -0.20, "bienest_2": -0.10, "actividades": -0.20,
    "ausentismo": +0.30, "edad": +0.25,
}


# ---------------------------------------------------------------------------
# 1. GENERAR DATOS
# ---------------------------------------------------------------------------
def _likert(rng, n, media):
    return np.clip(np.rint(rng.normal(media, 0.85, n)), 1, 4).astype(int)


def _z(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def generar(n, rng):
    grupo = rng.choice(["A", "B", "C"], size=n, p=[0.44, 0.32, 0.24])
    edad_min = {"A": 12, "B": 14, "C": 16}
    return pd.DataFrame({
        "grupo": grupo,
        "edad": np.clip([edad_min[g] + rng.integers(0, 3) for g in grupo], 12, 18),
        "ausentismo": rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.18, 0.09, 0.05]),
        "bienest_1": _likert(rng, n, 3.0), "bienest_2": _likert(rng, n, 3.0),
        "familia_1": _likert(rng, n, 3.1), "familia_2": _likert(rng, n, 3.2),
        "clima_1": _likert(rng, n, 2.9), "clima_2": _likert(rng, n, 2.8),
        "act_deporte": rng.binomial(1, 0.45, n), "act_arte": rng.binomial(1, 0.25, n),
        "act_religioso": rng.binomial(1, 0.30, n), "act_voluntariado": rng.binomial(1, 0.10, n),
    })


def simular(n, semilla, esc):
    rng = np.random.default_rng(semilla)
    d = generar(n, rng)
    act = d[ACTIVIDADES].sum(axis=1)
    lat = sum(p * _z(act if v == "actividades" else d[v]) for v, p in SUPUESTOS.items())
    lat = lat + rng.normal(0, esc["ruido_latente"], n)
    lat = (lat - lat.mean()) / lat.std()  # escala fija para no saturar la escala 1-4
    for item, desplaz in [("pares_1", 0.2), ("pares_2", 0.3), ("entorno_1", 0.15), ("riesgo_1", 0.35)]:
        valor = 1.9 + 0.75 * (lat - desplaz) + rng.normal(0, esc["ruido_item"], n)
        d[item] = np.clip(np.rint(valor), 1, 4).astype(int)
    d["indice"] = d[["pares_1", "pares_2", "entorno_1", "riesgo_1"]].mean(axis=1).round(2)
    d["nivel"] = pd.cut(d["indice"], [0, CORTE_MEDIO, CORTE_ALTO, 5],
                        labels=["Bajo", "Medio", "Alto"], right=False).astype(str)
    return d


# ---------------------------------------------------------------------------
# 2. MODELOS
# ---------------------------------------------------------------------------
def modelos_regresion():
    return {
        "Predecir la mediana": DummyRegressor(strategy="median"),
        "Árbol de decisión": DecisionTreeRegressor(max_depth=4, min_samples_leaf=15, random_state=SEMILLA),
        "Regresión lineal": LinearRegression(),
        "Gradient boosting": GradientBoostingRegressor(max_depth=2, n_estimators=300, learning_rate=0.05,
                                                       random_state=SEMILLA),
    }


def modelos_clasificacion(balanceado=True):
    cw = "balanced" if balanceado else None
    return {
        "Árbol de decisión": DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, class_weight=cw,
                                                    random_state=SEMILLA),
        "Bosque aleatorio": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                                   class_weight=cw, random_state=SEMILLA, n_jobs=-1),
        "Regresión logística": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000, class_weight=cw)),
    }


def r2_cv(modelo, X, y, semilla=SEMILLA):
    return cross_val_score(modelo, X, y, cv=KFold(5, shuffle=True, random_state=semilla), scoring="r2").mean()


def prueba_control(modelo, X, y, r2_real, n_perm, semilla=SEMILLA):
    rng = np.random.default_rng(semilla)
    nulos = np.array([r2_cv(modelo, X, rng.permutation(y), semilla) for _ in range(n_perm)])
    return (np.sum(nulos >= r2_real) + 1) / (n_perm + 1), nulos


# ---------------------------------------------------------------------------
# 3. ¿CUÁNTOS DATOS HACEN FALTA?
#    Detección: ¿el modelo supera a la prueba de control (p < 0.05)?
#    Precisión: ¿qué R² alcanza el mejor modelo con ese tamaño de muestra?
# ---------------------------------------------------------------------------
def curva(esc):
    filas = []
    for n in TAMANOS_CURVA:
        r2_lin, r2_gb, det = [], [], 0
        for rep in range(REPETICIONES_CURVA):
            d = simular(n, 10_000 + n * 7 + rep, esc)
            X, y = d[PREDICTORES], d["indice"].to_numpy()
            r = r2_cv(LinearRegression(), X, y, rep)
            p, _ = prueba_control(LinearRegression(), X, y, r, PERMUTACIONES_CURVA, rep)
            det += int(r > 0 and p < 0.05)
            r2_lin.append(r)
            r2_gb.append(r2_cv(modelos_regresion()["Gradient boosting"], X, y, rep))
        filas.append({"n": n, "potencia": det / REPETICIONES_CURVA,
                      "r2_lineal": float(np.mean(r2_lin)), "r2_boosting": float(np.mean(r2_gb))})
        print(f"    n = {n:>5}: detecta {filas[-1]['potencia']:.0%} · R² lineal {filas[-1]['r2_lineal']:+.3f}"
              f" · R² boosting {filas[-1]['r2_boosting']:+.3f}")
    return filas


def n_necesario(filas):
    r2_max = max(max(f["r2_lineal"], f["r2_boosting"]) for f in filas)
    for f in filas:
        r2 = max(f["r2_lineal"], f["r2_boosting"])
        if f["potencia"] >= POTENCIA_OBJETIVO and r2 >= PRECISION_OBJETIVO * r2_max:
            return {"n": f["n"], "r2_max": round(r2_max, 3)}
    return {"n": None, "r2_max": round(r2_max, 3)}


# ---------------------------------------------------------------------------
# 4. ANÁLISIS COMPLETO
# ---------------------------------------------------------------------------
def pct_alto(serie):
    return round(100 * float((serie == "Alto").mean()), 1)


def analisis(d):
    X, y, niv = d[PREDICTORES], d["indice"].to_numpy(), d["nivel"]
    niveles = ["Bajo", "Medio", "Alto"]

    # 4a. Regresión del índice: comparar modelos y controlar al mejor
    reg = {nom: round(float(r2_cv(m, X, y)), 3) for nom, m in modelos_regresion().items()}
    mejor_reg = max((k for k in reg if k != "Predecir la mediana"), key=reg.get)
    p, nulos = prueba_control(modelos_regresion()[mejor_reg], X, y, reg[mejor_reg], PERMUTACIONES_FINAL)
    mae = -cross_val_score(modelos_regresion()[mejor_reg], X, y, scoring="neg_mean_absolute_error",
                           cv=KFold(5, shuffle=True, random_state=SEMILLA)).mean()

    # 4b. Clasificación Bajo / Medio / Alto
    skf = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    preds = {nom: cross_val_predict(m, X, niv, cv=skf) for nom, m in modelos_clasificacion().items()}
    ba = {nom: round(float(balanced_accuracy_score(niv, pr)), 3) for nom, pr in preds.items()}
    azar = cross_val_predict(DummyClassifier(strategy="stratified", random_state=SEMILLA), X, niv, cv=skf)
    ba_azar = round(float(balanced_accuracy_score(niv, azar)), 3)
    mejor_cl = max(ba, key=ba.get)
    pred = preds[mejor_cl]
    matriz = confusion_matrix(niv, pred, labels=niveles)
    recall_alto = recall_score(niv, pred, labels=["Alto"], average="macro")

    # 4c. Importancia de factores (permutación) en el mejor clasificador
    modelo = modelos_clasificacion()[mejor_cl].fit(X, niv)
    imp = permutation_importance(modelo, X, niv, n_repeats=15, random_state=SEMILLA,
                                 scoring="balanced_accuracy", n_jobs=-1)
    importancia = sorted([{"variable": v, "nombre": NOMBRES[v], "importancia": round(float(m), 4),
                           "sd": round(float(s), 4)}
                          for v, m, s in zip(PREDICTORES, imp.importances_mean, imp.importances_std)],
                         key=lambda r: r["importancia"], reverse=True)

    # 4c bis. El árbol de decisión completo (3 niveles), para explicarlo
    arbol = modelos_clasificacion()["Árbol de decisión"].fit(X, niv)
    reglas = export_text(arbol, feature_names=[NOMBRES[c] for c in PREDICTORES])
    recall_alto_arbol = recall_score(niv, preds["Árbol de decisión"], labels=["Alto"], average="macro")

    # 4d. Patrones descriptivos
    act = d[ACTIVIDADES].sum(axis=1)
    patrones = {
        "apoyo_familiar": [{"categoria": str(k), "pct_alto": pct_alto(g["nivel"]), "n": len(g)}
                           for k, g in d.groupby("familia_1")],
        "pertenencia": [{"categoria": str(k), "pct_alto": pct_alto(g["nivel"]), "n": len(g)}
                        for k, g in d.groupby("clima_1")],
        "actividades": [{"categoria": lab, "pct_alto": pct_alto(d.loc[m, "nivel"]), "n": int(m.sum())}
                        for lab, m in [("Ninguna", act == 0), ("Una", act == 1), ("Dos o más", act >= 2)]],
    }

    # 4e. Escenarios de prevención, por grupo. Modelo sin pesos de clase para que
    #     el % promedio estimado coincida con la proporción observada.
    prob = modelos_clasificacion(balanceado=False)[mejor_cl].fit(X, niv)
    col_alto = list(prob.classes_).index("Alto")

    def escenario(cambios):
        dd = X.copy()
        for var, delta in cambios.items():
            if var == "actividad_extra":
                dd.loc[dd[ACTIVIDADES].sum(axis=1) == 0, "act_deporte"] = 1
            else:
                dd[var] = np.clip(dd[var] + delta, 1, 4)
        p_alto = prob.predict_proba(dd)[:, col_alto]
        res = {g: round(100 * float(p_alto[(d["grupo"] == g).to_numpy()].mean()), 1) for g in "ABC"}
        res["Total"] = round(100 * float(p_alto.mean()), 1)
        return res

    escenarios = [
        {"nombre": "Situación actual", "descripcion": "Sin cambios", "pct": escenario({})},
        {"nombre": "Talleres para familias", "descripcion": "Apoyo y supervisión familiar +1 punto",
         "pct": escenario({"familia_1": 1, "familia_2": 1})},
        {"nombre": "Clima escolar", "descripcion": "Pertenencia y relación con docentes +1 punto",
         "pct": escenario({"clima_1": 1, "clima_2": 1})},
        {"nombre": "Actividades extracurriculares", "descripcion": "Quien no participa en nada, se suma a una",
         "pct": escenario({"actividad_extra": 1})},
        {"nombre": "Estrategia combinada", "descripcion": "Las tres medidas a la vez",
         "pct": escenario({"familia_1": 1, "familia_2": 1, "clima_1": 1, "clima_2": 1,
                           "actividad_extra": 1})},
    ]

    return {
        "regresion": {"r2_por_modelo": reg, "mejor": mejor_reg, "r2_mejor": reg[mejor_reg],
                      "mae_mejor": round(float(mae), 3),
                      "r2_control_max": round(float(nulos.max()), 3), "p_control": round(float(p), 4),
                      "permutaciones": PERMUTACIONES_FINAL},
        "clasificacion": {"exactitud_por_modelo": ba, "mejor": mejor_cl, "exactitud_balanceada": ba[mejor_cl],
                          "exactitud_balanceada_azar": ba_azar, "recall_alto": round(float(recall_alto), 3),
                          "recall_alto_arbol": round(float(recall_alto_arbol), 3), "reglas_arbol": reglas,
                          "niveles": niveles, "matriz_n": matriz.tolist(),
                          "matriz_pct": (matriz / matriz.sum(axis=1, keepdims=True) * 100).round(1).tolist()},
        "importancia": importancia,
        "patrones": patrones,
        "escenarios": escenarios,
        "distribucion_niveles": {g: {n: int(((d["grupo"] == g) & (niv == n)).sum()) for n in niveles}
                                 for g in "ABC"},
    }


def main():
    import sys
    SALIDA.mkdir(parents=True, exist_ok=True)
    print(ROTULO)
    # Opcional: python src/simulacion.py prudente  -> recalcula solo ese escenario
    elegidos = [a for a in sys.argv[1:] if a in ESCENARIOS] or list(ESCENARIOS)
    previo = SALIDA / "resultados_simulados.json"
    anteriores = json.loads(previo.read_text(encoding="utf-8"))["escenarios_sim"] if previo.exists() else {}
    resultado = {"rotulo": ROTULO, "n_simulado": N_SIMULADO, "n_real_actual": N_REAL_ACTUAL,
                 "semilla": SEMILLA, "cortes": {"medio": CORTE_MEDIO, "alto": CORTE_ALTO},
                 "objetivos": {"potencia": POTENCIA_OBJETIVO, "precision": PRECISION_OBJETIVO},
                 "supuestos": {NOMBRES[k]: v for k, v in SUPUESTOS.items()}, "escenarios_sim": {k: v for k, v in anteriores.items()
                                                                  if k in ESCENARIOS}}
    columnas = ["grupo"] + PREDICTORES + ["pares_1", "pares_2", "entorno_1", "riesgo_1", "indice", "nivel"]
    for clave in elegidos:
        esc = ESCENARIOS[clave]
        print(f"\n== Escenario {clave} ==\n  Curva de cantidad de datos...")
        filas = curva(esc)
        d = simular(N_SIMULADO, SEMILLA, esc)
        d[columnas].to_csv(SALIDA / f"datos_SIMULADOS_{clave}.csv", index=False)
        res = analisis(d)
        resultado["escenarios_sim"][clave] = {
            "titulo": esc["titulo"], "ruido_latente": esc["ruido_latente"], "ruido_item": esc["ruido_item"],
            "curva": filas, "n_necesario": n_necesario(filas), **res}
        r, c = res["regresion"], res["clasificacion"]
        print(f"  Mejor regresión: {r['mejor']} R² = {r['r2_mejor']:+.3f} (p = {r['p_control']})")
        print(f"  Mejor clasificación: {c['mejor']} exactitud balanceada = {c['exactitud_balanceada']:.3f}"
              f" (azar {c['exactitud_balanceada_azar']:.3f}), acierto en Alto = {c['recall_alto']:.3f}")
        print(f"  Cantidad necesaria: {resultado['escenarios_sim'][clave]['n_necesario']}")
    resultado["escenarios_sim"] = {k: resultado["escenarios_sim"][k] for k in ESCENARIOS
                                   if k in resultado["escenarios_sim"]}
    (SALIDA / "resultados_simulados.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print("\nListo: data/simulado/")


if __name__ == "__main__":
    main()
