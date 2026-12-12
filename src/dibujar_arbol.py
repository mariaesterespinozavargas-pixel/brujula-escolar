"""
Dibuja el árbol de decisión (3 niveles) de cada escenario simulado.
Usa el mismo modelo que src/simulacion.py, entrenado con data/simulado/datos_SIMULADOS_<escenario>.csv.

    pip install -r requirements-analisis.txt matplotlib
    python src/dibujar_arbol.py
    -> assets/arbol_optimista.png, assets/arbol_prudente.png  (los muestra app.py)
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import simulacion as S

BASE = Path(__file__).resolve().parent.parent
SALIDA = BASE / "assets"
FONDO, TARJETA, TEXTO, TENUE, LINEA = "#0B1020", "#131A2E", "#E8ECF4", "#9AA4B8", "#3B4A7A"
NIVEL = {"Alto": "#DC3C3D", "Medio": "#FBB315", "Bajo": "#0AAC23"}
TINTA = {"Alto": "#FFFFFF", "Medio": "#0B0B0B", "Bajo": "#FFFFFF"}
RANGOS = {"edad": (12, 18, " años"), "ausentismo": (0, 3, " faltas")}


def etiquetas(var, umbral):
    """Convierte 'var <= 2.5' en textos claros para cada rama."""
    if var.startswith("act_"):
        return "No", "Sí"
    lo, hi, suf = RANGOS.get(var, (1, 4, ""))
    a, b = math.floor(umbral), math.ceil(umbral)
    izq = f"{lo}{suf}" if a == lo else f"{lo} a {a}{suf}"
    der = f"{hi}{suf}" if b == hi else f"{b} a {hi}{suf}"
    return izq, der


def dibujar(clave):
    d = pd.read_csv(BASE / "data" / "simulado" / f"datos_SIMULADOS_{clave}.csv")
    arbol = S.modelos_clasificacion()["Árbol de decisión"].fit(d[S.PREDICTORES], d["nivel"])
    t = arbol.tree_
    W, H = 11.2, 6.2
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    fig.patch.set_facecolor(FONDO)
    ys = [5.55, 4.1, 2.6, 0.75]
    anchos = [3.3, 3.0, 2.3, 1.1]

    def caja(x, y, w, h, txt, fc=TARJETA, tc=TEXTO, size=12, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=fc))
        ax.text(x, y, txt, ha="center", va="center", color=tc, fontsize=size,
                fontweight="bold" if bold else "normal", family="Inter")

    def rama(x1, y1, x2, y2, lab):
        ym = (y1 + y2) / 2
        ax.plot([x1, x1, x2, x2], [y1, ym, ym, y2], color=LINEA, lw=1.6)
        ax.text(x2, ym + 0.12, lab, ha="center", va="bottom", color=TENUE, fontsize=10.5, family="Inter")

    def nodo(i, prof, x0, x1):
        x = (x0 + x1) / 2
        es_hoja = t.children_left[i] == -1
        if es_hoja:
            nivel = arbol.classes_[t.value[i][0].argmax()]
            y = ys[min(prof, 3)] if prof < 3 else ys[3]
            caja(x, ys[3] if prof == 3 else y, 1.1, 0.6, nivel, NIVEL[nivel], TINTA[nivel], 12, True)
            return x, (ys[3] if prof == 3 else y) + 0.3
        var = S.PREDICTORES[t.feature[i]]
        w = anchos[prof]
        caja(x, ys[prof], w, 0.66, S.NOMBRES[var], size=14 - prof, bold=prof < 2)
        izq, der = etiquetas(var, t.threshold[i])
        for hijo, lab, a, b in [(t.children_left[i], izq, x0, x), (t.children_right[i], der, x, x1)]:
            cx, cy = nodo(hijo, prof + 1, a, b)
            rama(x, ys[prof] - 0.33, cx, cy, lab)
        return x, ys[prof] + 0.33

    nodo(0, 0, 0.15, W - 0.15)
    SALIDA.mkdir(exist_ok=True)
    fig.savefig(SALIDA / f"arbol_{clave}.png", facecolor=FONDO)
    plt.close(fig)
    print("Listo:", SALIDA / f"arbol_{clave}.png")


if __name__ == "__main__":
    for clave in S.ESCENARIOS:
        dibujar(clave)
