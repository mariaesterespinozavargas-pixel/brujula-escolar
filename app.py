"""
Brújula Escolar · Panel público
================================
Dos fuentes de datos, siempre separadas:

1. DATOS REALES  -> data/processed/resumen_publico.json
   Solo cifras agregadas de la encuesta (grupos de al menos 5 personas).
2. DATOS SIMULADOS -> data/simulado/resultados_simulados.json
   Generados por src/simulacion.py. No vienen de estudiantes.
   Para reemplazarlos por datos reales: docs/REEMPLAZAR_CON_DATOS_REALES.md
"""
import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
RESUMEN_REAL = BASE / "data" / "processed" / "resumen_publico.json"
RESUMEN_SIM = BASE / "data" / "simulado" / "resultados_simulados.json"

# ---------------------------------------------------------------------------
# Paleta (validada para daltonismo sobre el fondo de las tarjetas)
# ---------------------------------------------------------------------------
FONDO, TARJETA, BORDE = "#0B1020", "#131A2E", "rgba(255,255,255,.08)"
TEXTO, TENUE, REJILLA, EJE = "#E8ECF4", "#9AA4B8", "rgba(255,255,255,.06)", "#474F63"
ACENTO = "#338CED"
GRUPO = {"A": "#338CED", "B": "#E76624", "C": "#00A888"}           # identidad de grupo
NIVEL = {"Bajo": "#0AAC23", "Medio": "#FBB315", "Alto": "#DC3C3D"}  # estado, siempre con texto
SIMULADO = "#9887EF"                                                # sello de datos simulados
AZULES = [[0, "#1A2440"], [1, "#2370CD"]]                            # secuencial
DIVERGENTE = [[0, "#EB6263"], [0.5, "#383838"], [1, "#338CED"]]      # -1 … 0 … +1

st.set_page_config(page_title="Brújula Escolar", page_icon=":material/explore:", layout="wide")

CSS = f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, .stApp, [class*="css"] {{font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;}}
.stApp {{background: {FONDO};}}
.block-container {{padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1200px;}}
header[data-testid="stHeader"] {{background: transparent;}}

section[data-testid="stSidebar"] {{background: #080C18; border-right: 1px solid {BORDE};}}
section[data-testid="stSidebar"] .stButton button {{
  justify-content: flex-start !important; border: none !important; border-radius: 10px !important;
  padding: .55rem .8rem !important; font-size: .95rem !important; font-weight: 500 !important;}}
section[data-testid="stSidebar"] .stButton button > div {{justify-content: flex-start !important; width: 100%;}}
section[data-testid="stSidebar"] .stButton button[kind="tertiary"] {{color: {TENUE} !important;}}
section[data-testid="stSidebar"] .stButton button[kind="tertiary"]:hover {{
  background: rgba(255,255,255,.05) !important; color: {TEXTO} !important;}}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {{
  background: rgba(51,140,237,.16) !important; color: #CFE3FB !important;}}
.marca {{display:flex; align-items:center; gap:.7rem; margin: .2rem 0 1.6rem 0;}}
.marca-logo {{width:40px; height:40px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, {ACENTO}, #1B64BE); color:white; font-weight:700; font-size:1rem;}}
.marca-nombre {{font-family: Georgia, serif; font-size:1.2rem; color:{TEXTO}; line-height:1.1;}}
.marca-sub {{font-size:.75rem; color:{TENUE};}}
.seccion-menu {{font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:#6B7590;
  margin: 1.1rem 0 .35rem .3rem; font-weight:600;}}

h1, h2, h3 {{color: {TEXTO};}}
.eyebrow {{font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:{ACENTO}; font-weight:600;}}
.titulo {{font-family: Georgia, 'Times New Roman', serif; font-weight: 500; color:{TEXTO};
  font-size: 2.5rem; line-height: 1.15; margin: .3rem 0 .7rem 0;}}
.subtitulo {{font-family: Georgia, serif; font-weight: 500; color:{TEXTO}; font-size: 1.45rem; margin: 0 0 .3rem 0;}}
.lead {{color:#C3CADB; font-size:1.1rem; line-height:1.65; max-width: 780px;}}
.texto {{color:#C3CADB; font-size:1rem; line-height:1.6;}}
.nota {{color:{TENUE}; font-size:.85rem; line-height:1.5;}}

.tarjeta {{background:{TARJETA}; border:1px solid {BORDE}; border-radius:16px; padding:1.25rem 1.4rem; height:100%;}}
.kpi-valor {{font-size:2.1rem; font-weight:600; color:{TEXTO}; line-height:1.1;}}
.kpi-etiqueta {{color:{TENUE}; font-size:.85rem; margin-top:.35rem; line-height:1.4;}}
.kpi-extra {{color:#C3CADB; font-size:.8rem; margin-top:.5rem;}}

.chip {{display:inline-flex; align-items:center; gap:.4rem; padding:.22rem .7rem; border-radius:999px;
  font-size:.75rem; font-weight:600; letter-spacing:.02em;}}
.chip-real {{background: rgba(51,140,237,.15); color:#9CC8F6;}}
.chip-sim {{background: rgba(152,135,239,.18); color:#C9BFFA;}}
.chip-neg {{background: rgba(220,60,61,.16); color:#F3A3A3;}}
.chip-debil {{background: rgba(251,179,21,.15); color:#FBD27A;}}
.chip-ok {{background: rgba(10,172,35,.16); color:#8BE29A;}}

.banda-sim {{border:1px solid rgba(152,135,239,.45); background: rgba(152,135,239,.08); border-radius:14px;
  padding:.9rem 1.1rem; color:#DAD3FC; font-size:.95rem; line-height:1.5; margin: .4rem 0 1.4rem 0;}}
.banda-sim b {{color:#FFFFFF;}}
.paso {{display:flex; gap:.9rem; align-items:flex-start; margin:2.4rem 0 .6rem 0;}}
.paso-num {{flex:0 0 34px; height:34px; border-radius:50%; background:rgba(51,140,237,.15); color:#9CC8F6;
  display:flex; align-items:center; justify-content:center; font-weight:700;}}
.decision {{background:{TARJETA}; border:1px solid {BORDE}; border-left:3px solid {ACENTO};
  border-radius:12px; padding:1rem 1.2rem; margin-bottom:.7rem; color:#C3CADB; line-height:1.55;}}
.decision b {{color:{TEXTO};}}
hr {{border-color: {BORDE};}}
/* Tablet o ventana angosta: las columnas pasan a 2 por fila para que las cifras no se partan */
@media (max-width: 1180px) {{
  div[data-testid="stHorizontalBlock"] {{flex-wrap: wrap; row-gap: 1rem;}}
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{min-width: calc(50% - 1rem) !important;}}
}}
.kpi-valor {{white-space: nowrap;}}
@media (max-width: 760px) {{
  .titulo {{font-size: 1.9rem;}}
  .kpi-valor {{font-size: 1.6rem;}}
  .block-container {{padding-left: .9rem; padding-right: .9rem;}}
}}
</style>
"""
# Sin líneas vacías: una línea vacía corta el bloque HTML de Markdown y el CSS se ve como texto.
st.markdown("\n".join(l for l in CSS.splitlines() if l.strip()), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
@st.cache_data
def cargar(ruta: str):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def html(texto):
    st.markdown(texto, unsafe_allow_html=True)


def encabezado(eyebrow, titulo, lead=None, chip=None):
    chip_html = ""
    if chip == "real":
        chip_html = '<span class="chip chip-real">● Datos reales · cifras agregadas</span>'
    elif chip == "sim":
        chip_html = '<span class="chip chip-sim">◆ Datos simulados · no son de estudiantes</span>'
    html(f'<div class="eyebrow">{eyebrow}</div><div class="titulo">{titulo}</div>{chip_html}')
    if lead:
        html(f'<p class="lead" style="margin-top:.8rem">{lead}</p>')


def paso(num, titulo, texto=None):
    html(f'<div class="paso"><div class="paso-num">{num}</div><div>'
         f'<div class="subtitulo">{titulo}</div>'
         + (f'<div class="texto">{texto}</div>' if texto else "") + '</div></div>')


def kpi(valor, etiqueta, extra=None):
    html(f'<div class="tarjeta"><div class="kpi-valor">{valor}</div>'
         f'<div class="kpi-etiqueta">{etiqueta}</div>'
         + (f'<div class="kpi-extra">{extra}</div>' if extra else "") + '</div>')


def estilo(fig, alto=320, leyenda=False, marca_sim=False):
    fig.update_layout(
        height=alto, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO, size=13, family="Inter, system-ui, sans-serif"),
        margin=dict(l=10, r=20, t=40 if marca_sim else 20, b=10), showlegend=leyenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TENUE)),
        hoverlabel=dict(bgcolor="#1C2540", bordercolor=BORDE, font=dict(color=TEXTO)),
        bargap=0.35)
    fig.update_xaxes(automargin=True, showline=False, zeroline=False, gridcolor=REJILLA,
                     tickfont=dict(color=TENUE), title_font=dict(color=TENUE, size=12))
    fig.update_yaxes(automargin=True, showline=False, zeroline=False, gridcolor=REJILLA,
                     tickfont=dict(color=TENUE), title_font=dict(color=TENUE, size=12))
    if marca_sim:  # el gráfico mismo dice que es simulado, aunque se recorte o se comparta
        fig.add_annotation(text="◆ DATOS SIMULADOS", xref="paper", yref="paper", x=1, y=1.12,
                           xanchor="right", showarrow=False,
                           font=dict(size=11, color=SIMULADO, family="Inter, sans-serif"))
    return fig


def ver(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Gráficos · datos reales
# ---------------------------------------------------------------------------
def g_participacion(p):
    grupos = list(p)
    fig = go.Figure(go.Bar(
        x=grupos, y=[p[g] for g in grupos], width=0.45,
        marker=dict(color=[GRUPO[g] for g in grupos], cornerradius=4),
        text=[p[g] for g in grupos], textposition="outside", textfont=dict(color=TEXTO),
        hovertemplate="Grupo %{x}: %{y} participantes<extra></extra>"))
    fig.update_xaxes(ticktext=["A · 1.º y 2.º", "B · 3.º y 4.º", "C · 5.º y 6.º"], tickvals=grupos)
    fig.update_yaxes(visible=False, range=[0, max(p.values()) * 1.2])
    return estilo(fig, 280)


def g_ausentismo(aus):
    df = pd.DataFrame(aus)
    fig = go.Figure(go.Bar(
        x=df["grupo"], y=df["porc_con_falta"], width=0.45,
        marker=dict(color=[GRUPO[g] for g in df["grupo"]], cornerradius=4),
        text=[f"{v:.0f}%" for v in df["porc_con_falta"]], textposition="outside",
        textfont=dict(color=TEXTO), customdata=df["n"],
        hovertemplate="Grupo %{x}: %{y:.1f}% · n = %{customdata}<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, 60])
    return estilo(fig, 280)


def g_indice(idx):
    fig = go.Figure()
    for i, (g, v) in enumerate(idx.items()):
        fig.add_trace(go.Scatter(x=[v["q1"], v["q3"]], y=[g, g], mode="lines",
                                 line=dict(color=GRUPO[g], width=8), opacity=.35, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[v["mediana"]], y=[g], mode="markers+text",
            marker=dict(size=16, color=GRUPO[g], line=dict(color=FONDO, width=2)),
            text=[f"{v['mediana']:.2f}"], textposition="top center", textfont=dict(color=TEXTO),
            hovertemplate=f"Grupo {g} · mediana {v['mediana']:.2f}<br>Q1 {v['q1']:.2f} – Q3 {v['q3']:.2f}"
                          f" · n = {v['n']}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=["C", "B", "A"], range=[-0.5, 2.7], showgrid=False)
    fig.update_xaxes(range=[0.8, 4.2], title="Índice de riesgo · 1 = menor, 4 = mayor")
    return estilo(fig, 280)


def g_correlacion(corr):
    nombres = {"pares_1": "Pares 1", "pares_2": "Pares 2", "entorno_1": "Entorno", "riesgo_1": "Percepción"}
    et = list(corr)
    z = [[corr[a][b] for b in et] for a in et]
    fig = go.Figure(go.Heatmap(
        z=z, x=[nombres[e] for e in et], y=[nombres[e] for e in et], zmin=-1, zmax=1,
        colorscale=DIVERGENTE, xgap=2, ygap=2, showscale=False,
        text=[[f"{v:.2f}" for v in f] for f in z], texttemplate="%{text}",
        hovertemplate="%{y} · %{x}: r = %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return estilo(fig, 320)


def g_r2_real(sust, ctrl):
    nombres = ["Predecir la mediana", "Árbol · núcleo común", "Árbol · núcleo + B/C"]
    val = [sust["linea_base_r2"], sust["arbol_r2"], ctrl["r2_nucleo_mas_BC"]]
    fig = go.Figure(go.Bar(
        y=nombres, x=val, orientation="h", width=0.45, marker=dict(color=ACENTO, cornerradius=4),
        text=[f"{v:+.2f}" for v in val], textposition="outside", textfont=dict(color=TEXTO),
        hovertemplate="%{y}: R² = %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=TENUE, width=1, dash="dot"))
    fig.update_xaxes(range=[-0.35, 0.15], title="R² · 0 = no predice mejor que el promedio")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return estilo(fig, 230)


# ---------------------------------------------------------------------------
# Gráficos · datos simulados
# ---------------------------------------------------------------------------
ESC_COLOR = {"optimista": "#338CED", "prudente": "#E76624"}
ESC_NOMBRE = {"optimista": "Optimista", "prudente": "Prudente"}


def _marcar_n(fig, n_real, n_sim, ymax):
    # Las líneas usan el valor de n; las anotaciones en eje logarítmico usan log10(n)
    for n, txt, xa in [(n_real, f"Hoy: {n_real}", "right"), (n_sim, f"Recomendado: {n_sim}", "left")]:
        fig.add_vline(x=n, line=dict(color=EJE, width=1, dash="dot"))
        fig.add_annotation(x=math.log10(n), y=ymax, yref="y", text=txt, showarrow=False, xanchor=xa,
                           xshift=-4 if xa == "right" else 4, font=dict(color=TENUE, size=11))


def g_potencia(escs, n_real, n_sim):
    fig = go.Figure()
    fig.add_hline(y=80, line=dict(color="#0AAC23", width=1, dash="dot"),
                  annotation_text="80 %", annotation_position="bottom left",
                  annotation_font=dict(color="#8BE29A", size=11))
    for clave, e in escs.items():
        df = pd.DataFrame(e["curva"])
        fig.add_trace(go.Scatter(
            x=df["n"], y=df["potencia"] * 100, name=ESC_NOMBRE[clave], mode="lines+markers",
            line=dict(color=ESC_COLOR[clave], width=2),
            marker=dict(size=9, color=ESC_COLOR[clave], line=dict(color=FONDO, width=2)),
            hovertemplate=f"{ESC_NOMBRE[clave]} · n = %{{x}}<br>Detecta el patrón en %{{y:.0f}}% "
                          "de las muestras<extra></extra>"))
    _marcar_n(fig, n_real, n_sim, 108)
    xs = pd.DataFrame(next(iter(escs.values()))["curva"])["n"]
    fig.update_xaxes(title="Cantidad de respuestas (n)", type="log", tickvals=xs, ticktext=[str(v) for v in xs])
    fig.update_yaxes(title="Detecta el patrón (%)", range=[0, 115], ticksuffix="%")
    return estilo(fig, 330, leyenda=True, marca_sim=True)


def g_precision(escs, n_real, n_sim):
    fig = go.Figure()
    for clave, e in escs.items():
        df = pd.DataFrame(e["curva"])
        r2 = df[["r2_lineal", "r2_boosting"]].max(axis=1)
        fig.add_trace(go.Scatter(
            x=df["n"], y=r2, name=ESC_NOMBRE[clave], mode="lines+markers",
            line=dict(color=ESC_COLOR[clave], width=2),
            marker=dict(size=9, color=ESC_COLOR[clave], line=dict(color=FONDO, width=2)),
            hovertemplate=f"{ESC_NOMBRE[clave]} · n = %{{x}}<br>R² del mejor modelo = %{{y:+.3f}}<extra></extra>"))
    _marcar_n(fig, n_real, n_sim, 0.95)
    fig.add_hline(y=0, line=dict(color=TENUE, width=1, dash="dot"))
    xs = pd.DataFrame(next(iter(escs.values()))["curva"])["n"]
    fig.update_xaxes(title="Cantidad de respuestas (n)", type="log", tickvals=xs, ticktext=[str(v) for v in xs])
    fig.update_yaxes(title="Precisión (R² en validación)", range=[-0.2, 1.0])
    return estilo(fig, 330, leyenda=True, marca_sim=True)


def g_modelos(reg):
    nombres = list(reg["r2_por_modelo"])
    val = [reg["r2_por_modelo"][n] for n in nombres]
    colores = [ACENTO if n == reg["mejor"] else EJE for n in nombres]
    fig = go.Figure(go.Bar(
        y=nombres, x=val, orientation="h", width=0.5, marker=dict(color=colores, cornerradius=4),
        text=[f"{v:+.2f}" for v in val], textposition="outside", textfont=dict(color=TEXTO),
        cliponaxis=False, hovertemplate="%{y}: R² = %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=reg["r2_control_max"], line=dict(color=NIVEL["Alto"], width=1, dash="dash"),
                  annotation_text="control (datos barajados)", annotation_position="bottom right",
                  annotation_font=dict(color="#F3A3A3", size=11))
    fig.add_vline(x=0, line=dict(color=TENUE, width=1, dash="dot"))
    fig.update_xaxes(range=[min(-0.25, min(val) * 1.5), 1.0], title="R² · 1 = predicción perfecta")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return estilo(fig, 260, marca_sim=True)


def g_clasificadores(ex, azar):
    nombres = ["Al azar", "Un árbol (3 niveles)", "Bosque de 300 árboles", "Regresión logística"]
    claves = [None, "Árbol de decisión", "Bosque aleatorio", "Regresión logística"]
    val = [azar] + [ex.get(k, 0) for k in claves[1:]]
    colores = [EJE, ACENTO, ACENTO, "#64748B"]
    fig = go.Figure(go.Bar(
        y=nombres, x=[v * 100 for v in val], orientation="h", width=0.55,
        marker=dict(color=colores, cornerradius=4), cliponaxis=False,
        text=[f"{v * 100:.0f}%" for v in val], textposition="outside", textfont=dict(color=TEXTO),
        hovertemplate="%{y}: %{x:.0f}% de acierto balanceado<extra></extra>"))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title="Acierto en el nivel de riesgo")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return estilo(fig, 300, marca_sim=True)


def g_matriz(cl):
    niv = cl["niveles"]
    z = cl["matriz_pct"]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"Predice {n}" for n in niv], y=[f"Real {n}" for n in niv], zmin=0, zmax=100,
        colorscale=AZULES, xgap=2, ygap=2, showscale=False, customdata=cl["matriz_n"],
        text=[[f"{v:.0f}%" for v in f] for f in z], texttemplate="%{text}", textfont=dict(color="#FFFFFF"),
        hovertemplate="%{y} → %{x}: %{z:.1f}% (%{customdata} casos)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return estilo(fig, 300, marca_sim=True)


def g_importancia(imp):
    df = pd.DataFrame(imp).head(8).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=df["nombre"], x=df["importancia"] * 100, orientation="h", width=0.55,
        marker=dict(color=ACENTO, cornerradius=4),
        error_x=dict(type="data", array=df["sd"] * 100, color=TENUE, thickness=1, width=3),
        hovertemplate="%{y}: %{x:.1f} puntos<extra></extra>"))
    fig.update_xaxes(title="Cuánto empeora el modelo si se elimina el factor (puntos de exactitud)")
    fig.update_yaxes(showgrid=False)
    return estilo(fig, 360, marca_sim=True)


def g_patron(filas, titulo_x, etiquetas=None):
    cats = [f["categoria"] for f in filas]
    if etiquetas:
        cats = [etiquetas.get(c, c) for c in cats]
    fig = go.Figure(go.Bar(
        x=cats, y=[f["pct_alto"] for f in filas], width=0.5,
        marker=dict(color=NIVEL["Alto"], cornerradius=4),
        text=[f"{f['pct_alto']:.0f}%" for f in filas], textposition="outside", textfont=dict(color=TEXTO),
        customdata=[f["n"] for f in filas],
        hovertemplate="%{x}: %{y:.1f}% en riesgo alto · n = %{customdata}<extra></extra>"))
    fig.update_yaxes(visible=False, range=[0, max(f["pct_alto"] for f in filas) * 1.3])
    fig.update_xaxes(title=titulo_x, type="category")
    return estilo(fig, 260, marca_sim=True)


def g_escenarios(esc, grupo):
    nombres = [e["nombre"] for e in esc]
    val = [e["pct"][grupo] for e in esc]
    base = val[0]
    fig = go.Figure(go.Bar(
        y=nombres, x=val, orientation="h", width=0.5,
        marker=dict(color=[EJE] + [ACENTO] * (len(val) - 1), cornerradius=4),
        text=[f"{v:.1f}%" + ("" if i == 0 else f"  ({v - base:+.1f})") for i, v in enumerate(val)],
        textposition="outside", textfont=dict(color=TEXTO),
        customdata=[e["descripcion"] for e in esc],
        hovertemplate="%{y}<br>%{customdata}<br>Riesgo alto estimado: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Estudiantes en riesgo alto, estimado (%)", range=[0, max(val) * 1.45],
                     ticksuffix="%")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return estilo(fig, 320, marca_sim=True)


def g_niveles(dist):
    fig = go.Figure()
    for niv in ["Bajo", "Medio", "Alto"]:
        tot = {g: sum(dist[g].values()) for g in dist}
        fig.add_trace(go.Bar(
            name=niv, x=list(dist), y=[100 * dist[g][niv] / tot[g] for g in dist],
            marker=dict(color=NIVEL[niv], line=dict(color=FONDO, width=2)),
            text=[f"{100 * dist[g][niv] / tot[g]:.0f}%" for g in dist], textposition="inside",
            textfont=dict(color="#0B0B0B" if niv == "Medio" else "#FFFFFF"),
            hovertemplate=f"Grupo %{{x}} · {niv}: %{{y:.1f}}%<extra></extra>"))
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(visible=False)
    fig.update_xaxes(ticktext=["A · 1.º y 2.º", "B · 3.º y 4.º", "C · 5.º y 6.º"], tickvals=list(dist))
    return estilo(fig, 300, leyenda=True, marca_sim=True)


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------
def pag_inicio(r, s):
    encabezado("Proyecto de investigación escolar", "Brújula Escolar",
               "Un sistema de análisis de datos en Python para estudiar los factores individuales, "
               "familiares, escolares y sociales asociados al riesgo de consumo de sustancias en "
               "estudiantes de secundaria. Su objetivo es orientar la <b>prevención</b>, no identificar "
               "a nadie: la encuesta es anónima y aquí solo se muestran cifras agregadas.")
    html('<div style="height:1.2rem"></div>')
    c1, c2, c3, c4 = st.columns(4)
    total = sum(r["participacion"].values())
    with c1: kpi(total, "respuestas reales<br>de 1.º a 6.º de secundaria")
    with c2: kpi("3", "grupos por edad<br>con encuestas adaptadas")
    with c3: kpi(f"{r['modelo_ausentismo']['prevalencia_pct']:.0f} %", "reporta al menos una falta<br>en el último mes")
    with c4: kpi(f"{s['n_simulado']:,}".replace(",", " ") if s else "—",
                 "respuestas simuladas<br>para probar el método")

    html('<div style="height:2rem"></div>')
    a, b = st.columns(2)
    with a:
        html('<div class="tarjeta"><span class="chip chip-real">● Datos reales</span>'
             '<div class="subtitulo" style="margin-top:.8rem">Lo que dice hoy la encuesta</div>'
             '<p class="texto">Participación, índice de riesgo por grupo y resultados de los modelos con '
             'las respuestas reales. Con esta muestra, el índice todavía no se puede predecir: '
             'es un resultado honesto y se explica en detalle.</p></div>')
    with b:
        html('<div class="tarjeta"><span class="chip chip-sim">◆ Datos simulados</span>'
             '<div class="subtitulo" style="margin-top:.8rem">Lo que el sistema puede hacer</div>'
             '<p class="texto">Con respuestas generadas por computadora se comprueba que, con datos '
             'suficientes, el sistema predice el nivel de riesgo con precisión, identifica los factores '
             'que más pesan y compara estrategias de prevención.</p></div>')
    html('<p class="nota" style="margin-top:1.4rem">Usa el menú de la izquierda para navegar. '
         'En la tablet, ábrelo con el botón › de la esquina superior.</p>')


def pag_participacion(r):
    encabezado("Datos reales", "Participación y ausentismo",
               "Encuesta anónima y voluntaria. El índice mide exposición y vulnerabilidad percibida, "
               "no consumo.", chip="real")
    a, b = st.columns(2)
    with a:
        paso("1", "Respuestas por grupo")
        ver(g_participacion(r["participacion"]))
    with b:
        paso("2", "Estudiantes con al menos una falta")
        ver(g_ausentismo(r["ausentismo_por_grupo"]))
    html('<p class="nota">El ausentismo es autorreportado, no proviene del registro del colegio. '
         'La diferencia entre grupos puede deberse a varios factores y no se atribuye solo al grupo.</p>')


def pag_indice(r):
    encabezado("Datos reales", "Índice de riesgo por grupo",
               "Mediana y rango central (del cuartil 1 al 3). El grupo C es más alto que A y B "
               "(p ≈ 0.002). A y B no se distinguen (p = 0.68).", chip="real")
    paso("1", "Mediana por grupo")
    ver(g_indice(r["indice_por_grupo"]))
    paso("2", "Relación entre los ítems del índice",
         "Las dos preguntas de presión de pares se relacionan (r = 0.53). Entorno y percepción de "
         "riesgo casi no se relacionan con ellas.")
    ver(g_correlacion(r["correlacion_items_indice"]))


def pag_modelos(r):
    sust, ctrl, aus = r["modelo_sustancias"], r["control_BC"], r["modelo_ausentismo"]
    encabezado("Datos reales", "Resultados de los modelos",
               "Un modelo solo cuenta como predictivo si supera a la línea base y a la prueba de "
               "control con datos barajados.", chip="real")
    html('<div style="height:.8rem"></div><span class="chip chip-neg">✕ No predictivo</span>')
    paso("1", "Predecir el índice de riesgo",
         f"Ningún modelo supera a predecir la mediana (n = {sust['n_usadas']}). Las preguntas propias "
         f"de B y C tampoco mejoran la predicción (p = {ctrl['p_permutacion']}, n = {ctrl['n']}).")
    ver(g_r2_real(sust, ctrl))
    html('<div style="height:.8rem"></div><span class="chip chip-debil">▲ Señal débil</span>')
    paso("2", "Ausentismo")
    a, b, c = st.columns(3)
    with a: kpi(f"{aus['auc_arbol']:.2f}", "AUC del modelo", "0.50 = azar · 1.00 = perfecto")
    with b: kpi(f"{aus['p_permutacion']}", "p frente a datos barajados")
    with c: kpi(f"{aus['n_usadas']}", "respuestas usadas")
    html('<div style="height:.8rem"></div>')
    for adv in aus["advertencias"]:
        html(f'<p class="texto">· {adv}</p>')
    html('<div class="decision" style="margin-top:1rem"><b>¿Por qué no predice?</b> Puede que la relación '
         'no exista, o que 291 respuestas no alcancen para verla. En la <b>demostración con datos simulados</b>, '
         'con efectos pequeños se necesitan unas 1 200 respuestas para que el modelo sea estable.</div>')


def pag_simulacion(s):
    escs = s["escenarios_sim"]
    encabezado("Demostración del método", "¿Qué pasaría con datos suficientes?",
               "Esta sección aplica el sistema a respuestas generadas por computadora. Muestra que, con "
               "datos suficientes y una encuesta que capte bien los factores, el modelo predice el nivel "
               "de riesgo con precisión y ayuda a decidir qué prevención priorizar.", chip="sim")
    html(f'<div class="banda-sim"><b>Importante.</b> Estos {s["n_simulado"]} registros son inventados '
         'y las relaciones entre factores se definieron a propósito. Los resultados <b>muestran lo que el '
         'sistema puede hacer, no describen al colegio</b>. Cuando haya datos reales suficientes, esta '
         'sección se reemplaza por ellos.</div>')

    opciones = {"optimista": "Optimista · modelo preciso", "prudente": "Prudente · efectos pequeños"}
    clave = st.segmented_control("Escenario", [k for k in opciones if k in escs], default="optimista",
                                 format_func=opciones.get, label_visibility="collapsed") or "optimista"
    e = escs[clave]
    reg, cl = e["regresion"], e["clasificacion"]
    html('<p class="nota">' + ('Escenario optimista: la encuesta capta casi todo lo que influye en el riesgo, '
                               'con poco ruido.' if clave == "optimista" else
                               'Escenario prudente: efectos pequeños y mucho ruido, parecido a lo que mostraron '
                               'los datos reales. Hay patrón, pero es débil.') + '</p>')

    paso("1", "¿Qué tan preciso es el modelo?",
         "Se compararon varios modelos con validación cruzada de 5 pliegues: el modelo se evalúa siempre "
         "con estudiantes simulados que no vio al entrenar.")
    a, b, c = st.columns(3)
    with a: kpi(f"{100 * cl['exactitud_balanceada']:.0f} %", "acierto en el nivel de riesgo (Bajo / Medio / Alto)",
                f"{cl['mejor']} · al azar: {100 * cl['exactitud_balanceada_azar']:.0f} %")
    with b: kpi(f"{100 * cl['recall_alto']:.0f} %", "de los casos de riesgo alto detectados",
                "sensibilidad en el nivel Alto")
    with c: kpi(f"{reg['r2_mejor']:.2f}", "R² al predecir el índice (1 a 4)",
                f"{reg['mejor']} · error medio ±{reg['mae_mejor']:.2f} puntos · p = {reg['p_control']}")
    html('<div style="height:.6rem"></div>')
    x, y = st.columns([1.15, 1])
    with x:
        html('<div class="texto"><b>Comparación de modelos</b></div>')
        ver(g_modelos(reg))
    with y:
        html(f'<div class="texto"><b>Aciertos por nivel · {cl["mejor"]}</b></div>')
        ver(g_matriz(cl))
    html('<p class="nota">Al predecir el índice (1 a 4), el árbol de decisión queda por debajo: cuando muchos '
         'factores suman un poco cada uno, la regresión funciona mejor. Para clasificar en niveles, un bosque de '
         'árboles recupera buena parte de esa precisión (paso 2).</p>')

    paso("2", "Así decide el árbol de decisión",
         "El árbol hace preguntas en orden: primero la que mejor separa los niveles de riesgo, y luego "
         "repite en cada rama. Se puede explicar a un docente o a una familia.")
    imagen = BASE / "assets" / f"arbol_{clave}.png"
    a, b = st.columns([1.6, 1])
    with a:
        if imagen.exists():
            st.image(str(imagen), width="stretch")
            html('<p class="nota">◆ Datos simulados. Escala de 1 (nunca) a 4 (siempre).'
                 + (' Con efectos pequeños, algunas ramas no tienen lógica (por ejemplo, más relación con '
                    'docentes lleva a riesgo Alto): es una señal de que el árbol está aprendiendo ruido.'
                    if clave == "prudente" else '') + '</p>')
        else:
            st.code(cl.get("reglas_arbol", ""), language=None)
    with b:
        ex = cl["exactitud_por_modelo"]
        ver(g_clasificadores(ex, cl["exactitud_balanceada_azar"]))
    html(f'<p class="nota">Un solo árbol acierta el {100 * ex.get("Árbol de decisión", 0):.0f} %: es fácil de explicar, '
         f'pero poco preciso. Un bosque de 300 árboles que votan sube a {100 * ex.get("Bosque aleatorio", 0):.0f} %. '
         'La regresión logística se muestra como referencia.</p>')

    paso("3", "¿Qué factores pesan más?",
         "Importancia por permutación: cuánto empeora el modelo si se desordena cada factor.")
    ver(g_importancia(e["importancia"]))

    paso("4", "Patrones que se pueden mostrar a la comunidad educativa")
    p = e["patrones"]
    escala = {"1": "1 · Nunca", "2": "2", "3": "3", "4": "4 · Siempre"}
    a, b, c = st.columns(3)
    with a:
        html('<div class="texto"><b>Apoyo familiar</b></div>')
        ver(g_patron(p["apoyo_familiar"], "Puede hablar con su familia", escala))
    with b:
        html('<div class="texto"><b>Pertenencia al colegio</b></div>')
        ver(g_patron(p["pertenencia"], "Se siente parte del colegio", escala))
    with c:
        html('<div class="texto"><b>Actividades extracurriculares</b></div>')
        ver(g_patron(p["actividades"], "Cantidad de actividades"))
    html('<p class="nota">Porcentaje de estudiantes simulados en riesgo alto dentro de cada respuesta.</p>')
    ver(g_niveles(e["distribucion_niveles"]))

    paso("5", "De los datos a las decisiones",
         "El modelo estima cuántos estudiantes estarían en riesgo alto si mejorara un factor de "
         "protección en todo el grupo. Nunca se aplica a un estudiante concreto.")
    grupo = st.segmented_control("Grupo", ["Total", "A", "B", "C"], default="Total",
                                 label_visibility="collapsed", key="grupo_esc")
    ver(g_escenarios(e["escenarios"], grupo or "Total"))
    esc = {x["nombre"]: x["pct"] for x in e["escenarios"]}
    top = e["importancia"][0]["nombre"]
    actual, fam, comb = esc["Situación actual"], esc["Talleres para familias"], esc["Estrategia combinada"]
    html(f'<div class="decision"><b>1. Priorizar a las familias.</b> {top} es el factor que más pesa. '
         f'Talleres para familias bajarían el riesgo alto de {actual["Total"]:.1f} % a {fam["Total"]:.1f} %.</div>')
    html(f'<div class="decision"><b>2. Empezar por el grupo C.</b> Es el grupo con más estudiantes en riesgo '
         f'alto estimado ({actual["C"]:.1f} %): ahí la prevención llega a más personas que lo necesitan.</div>')
    html(f'<div class="decision"><b>3. Combinar medidas.</b> Juntas, las tres estrategias reducirían el riesgo '
         f'alto a {comb["Total"]:.1f} %, más que cualquiera por separado.</div>')
    html('<p class="nota">En la simulación, los factores causan el riesgo porque así se programaron. '
         'Con datos reales, el modelo solo muestra asociaciones: para confirmar que una medida funciona '
         'hace falta evaluarla antes y después de aplicarla.</p>')

    n_pru = escs.get("prudente", {}).get("n_necesario", {}).get("n") or s["n_simulado"]
    paso("6", "¿Cuántos datos reales hacen falta?",
         "Se repitió la simulación 20 veces para cada tamaño de muestra, en los dos escenarios. "
         "Para planificar se usa el escenario prudente, porque es el que más se parece a los datos reales.")
    a, b = st.columns(2)
    with a:
        html('<div class="texto"><b>Detectar el patrón</b></div>')
        ver(g_potencia(escs, s["n_real_actual"], n_pru))
    with b:
        html('<div class="texto"><b>Precisión del mejor modelo</b></div>')
        ver(g_precision(escs, s["n_real_actual"], n_pru))
    pot_pru = {f["n"]: f["potencia"] for f in escs["prudente"]["curva"]} if "prudente" in escs else {}
    n_det = next((n for n, v in sorted(pot_pru.items()) if v >= s["objetivos"]["potencia"]), None)
    c1, c2, c3 = st.columns(3)
    with c1: kpi(s["n_real_actual"], "respuestas reales hoy",
                 f"Escenario prudente: detecta el patrón el {100 * pot_pru.get(s['n_real_actual'], 0):.0f} % de las veces")
    with c2: kpi(n_det or "—", "respuestas mínimas", "para detectar el patrón en al menos 8 de cada 10 muestras")
    with c3: kpi(n_pru, "respuestas recomendadas",
                 "para alcanzar el 90 % de la precisión máxima; unas 250-300 por grupo")

    paso("7", "Cómo se reemplaza por datos reales")
    html(f'<div class="tarjeta texto">'
         f'<p>1. Aplicar la encuesta hasta reunir <b>al menos {n_det or 500} respuestas</b> '
         f'(recomendado: <b>{n_pru}</b>), por ejemplo en varios colegios o en varias aplicaciones.</p>'
         f'<p>2. Guardar el archivo anonimizado solo en la computadora, nunca en GitHub.</p>'
         f'<p>3. Correr los mismos modelos y exportar únicamente cifras agregadas.</p>'
         f'<p>4. Revisar los cortes de nivel (Bajo &lt; {s["cortes"]["medio"]}, Alto ≥ {s["cortes"]["alto"]}).</p>'
         f'<p class="nota">Guía completa en <code>docs/REEMPLAZAR_CON_DATOS_REALES.md</code> del repositorio.</p>'
         f'</div>')


def pag_metodologia(s):
    encabezado("Cómo se hizo", "Metodología")
    a, b = st.columns(2)
    with a:
        html('<div class="tarjeta texto">'
             '<div class="subtitulo">Datos reales</div>'
             '<p>Encuesta anónima y voluntaria a estudiantes de 1.º a 6.º de secundaria, en tres grupos '
             'por edad (A, B y C), con un núcleo común de 13 ítems.</p>'
             '<p>El índice de riesgo promedia presión de pares, entorno y percepción de riesgo. '
             'Va de 1 a 4.</p>'
             '<p>Modelos: árboles de decisión con validación cruzada de 5 pliegues y prueba de control '
             'por permutación. Un modelo es predictivo solo si supera esa prueba.</p>'
             '<p>Privacidad: solo se publican cifras agregadas. Los grupos con menos de 5 personas '
             'se ocultan.</p></div>')
    with b:
        html('<div class="tarjeta texto">'
             '<div class="subtitulo">Datos simulados</div>'
             f'<p>{s["n_simulado"]} registros generados con <code>src/simulacion.py</code> '
             f'(semilla {s["semilla"]}). Solo se usaron los nombres y escalas de las variables, nunca '
             'las respuestas reales.</p>'
             '<p>Dos escenarios: <b>optimista</b> (la encuesta capta bien el riesgo) y <b>prudente</b> '
             '(efectos pequeños, como los datos reales). Los pesos de cada factor son los mismos; cambia el ruido.</p>'
             '<p>Modelos comparados: árbol de decisión, regresión lineal y logística, gradient boosting y '
             'bosque aleatorio, con validación cruzada de 5 pliegues y prueba de control.</p>'
             '<p>Limitaciones: un solo colegio, datos autorreportados y efectos simulados que pueden '
             'no coincidir con la realidad.</p></div>')
    if s:
        html('<div style="height:1rem"></div>')
        with st.expander("Supuestos de la simulación (peso de cada factor)"):
            st.dataframe(pd.DataFrame({"Factor": list(s["supuestos"]),
                                       "Efecto asumido": list(s["supuestos"].values())}),
                         hide_index=True, width="stretch")
            st.caption("Negativo = factor de protección. Positivo = factor de riesgo. "
                       "Escala estandarizada.")


# ---------------------------------------------------------------------------
# Menú
# ---------------------------------------------------------------------------
MENU = [
    ("Panorama", [("inicio", "Inicio", ":material/home:")]),
    ("Datos reales", [("participacion", "Participación", ":material/groups:"),
                      ("indice", "Índice por grupo", ":material/bar_chart:"),
                      ("modelos", "Modelos", ":material/hub:")]),
    ("Datos simulados", [("simulacion", "Demostración", ":material/science:")]),
    ("Proyecto", [("metodologia", "Metodología", ":material/description:")]),
]


def logo():
    """Foto solo en la computadora (static/avatar.jpg o .png, bloqueada por .gitignore).
    En la versión publicada no existe y se muestra el logotipo."""
    ruta = next(iter((BASE / "static").glob("avatar.*")), None) if (BASE / "static").exists() else None
    if ruta:
        import base64
        mime = "image/png" if ruta.suffix.lower() == ".png" else "image/jpeg"
        datos = base64.b64encode(ruta.read_bytes()).decode()
        return (f'<img src="data:{mime};base64,{datos}" style="width:40px;height:40px;'
                f'border-radius:12px;object-fit:cover">')
    return '<div class="marca-logo">BE</div>'


def menu(activa):
    with st.sidebar:
        html(f'<div class="marca">{logo()}<div>'
             '<div class="marca-nombre">Brújula Escolar</div>'
             '<div class="marca-sub">Bienestar y prevención escolar</div></div></div>')
        for seccion, paginas in MENU:
            html(f'<div class="seccion-menu">{seccion}</div>')
            for clave, nombre, icono in paginas:
                if st.button(nombre, icon=icono, key=f"nav_{clave}", width="stretch",
                             type="primary" if clave == activa else "tertiary"):
                    st.session_state["pagina"] = clave
                    st.rerun()
        html('<p class="nota" style="margin-top:2rem">ODS 3 · Salud y bienestar<br>'
             'ODS 4 · Educación de calidad</p>')


def main():
    if not RESUMEN_REAL.exists():
        st.error("Falta data/processed/resumen_publico.json.")
        return
    r = cargar(str(RESUMEN_REAL))
    s = cargar(str(RESUMEN_SIM)) if RESUMEN_SIM.exists() else None

    claves = [c for _, ps in MENU for c, _, _ in ps]
    activa = st.session_state.get("pagina", "inicio")
    activa = activa if activa in claves else "inicio"
    menu(activa)

    if activa == "inicio":
        pag_inicio(r, s)
    elif activa == "participacion":
        pag_participacion(r)
    elif activa == "indice":
        pag_indice(r)
    elif activa == "modelos":
        pag_modelos(r)
    elif activa == "simulacion":
        if s:
            pag_simulacion(s)
        else:
            st.warning("Falta data/simulado/resultados_simulados.json. Ejecuta: python src/simulacion.py")
    else:
        pag_metodologia(s or {"n_simulado": "—", "semilla": "—", "supuestos": {}})


if __name__ == "__main__":
    main()
