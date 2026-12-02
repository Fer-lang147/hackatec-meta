"""Dashboard HackaTEC 2026 — Pronóstico META (enero 2027).
Lee los archivos que genera el notebook en la carpeta outputs/.
Correr:  streamlit run app.py
"""
import json, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = "outputs"
st.set_page_config(page_title="META · Pronóstico ene-2027", page_icon="📈", layout="wide")

@st.cache_data
def cargar():
    leer = lambda f, **k: pd.read_csv(os.path.join(OUT, f), **k) if os.path.exists(os.path.join(OUT, f)) else None
    with open(os.path.join(OUT, "pronostico_final.json")) as f:
        final = json.load(f)
    return {
        "final": final,
        "precios": leer("precios_mensuales.csv", parse_dates=["fecha"], index_col="fecha"),
        "bt": leer("backtest.csv", parse_dates=["fecha"], index_col="fecha"),
        "met": leer("metricas.csv", index_col="modelo"),
        "met25": leer("metricas_2025.csv", index_col="modelo"),
        "cob": leer("cobertura.csv", index_col="metodo"),
        "sent": leer("sentimiento_8k.csv", parse_dates=["fecha"]),
        "imp": leer("shap_importancia.csv", index_col=0),
        "sv0": leer("shap_final.csv", index_col=0),
        "dens": leer("opciones_densidad.csv"),
    }

d = cargar()
fin, P = d["final"], d["precios"]["META"]
p0, pron = fin["precio_origen"], fin["pronostico"]
lo80, hi80 = fin["intervalos"]["80"]
lo95, hi95 = fin["intervalos"]["95"]
opt = fin.get("opciones") or {}

st.title("📈 META · Pronóstico del cierre de enero 2027")
st.caption(f"Origen: cierre {fin['fecha_origen']} · Objetivo: {fin['fecha_objetivo']} · Horizonte {fin['H_meses']} meses · "
           "Ensamble ML + Chronos · Intervalos conformales")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pronóstico ene-2027", f"${pron:,.2f}", f"{100*(pron/p0-1):+.1f}% vs nov-2026")
c2.metric("Intervalo 80% (conformal)", f"${lo80:,.0f} – ${hi80:,.0f}")
c3.metric("Intervalo 95% (conformal)", f"${lo95:,.0f} – ${hi95:,.0f}")
if opt:
    c4.metric("Opciones 10–90% (mercado)", f"${opt['q100']:,.0f} – ${opt['q900']:,.0f}", f"IV ATM {opt['iv_atm']:.0%}", delta_color="off")

tabs = st.tabs(["🎯 Pronóstico", "🧪 Backtest", "📰 Sentimiento FinBERT", "🔍 Explicabilidad", "🧩 Opciones"])

with tabs[0]:
    hist = P[P.index >= P.index[-1] - pd.DateOffset(months=36)]
    objetivo = pd.Timestamp(fin["fecha_objetivo"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="META real", line=dict(color="#111", width=2)))
    for (lo, hi), nombre, op in [((lo95, hi95), "Conformal 95%", 0.15), ((lo80, hi80), "Conformal 80%", 0.3)]:
        fig.add_trace(go.Scatter(x=[hist.index[-1], objetivo, objetivo, hist.index[-1]], y=[p0, hi, lo, p0],
                                 fill="toself", fillcolor=f"rgba(37,99,235,{op})", line=dict(width=0), name=nombre))
    fig.add_trace(go.Scatter(x=[hist.index[-1], objetivo], y=[p0, pron], name="Pronóstico ensamble",
                             line=dict(color="#2563eb", dash="dash"), mode="lines+markers"))
    if opt:
        fig.add_trace(go.Scatter(x=[objetivo, objetivo], y=[opt["q100"], opt["q900"]], name="Opciones 10–90%",
                                 mode="lines+markers", line=dict(color="#f59e0b", width=6)))
    fig.update_layout(height=480, hovermode="x unified", yaxis_title="USD")
    st.plotly_chart(fig, use_container_width=True)

    tabla = pd.DataFrame({"Rendimiento 2m": pd.Series(fin["modelos_rend"]) * 100,
                          "Precio ene-2027": pd.Series(fin["modelos_precio"])}).round(2)
    st.subheader("Pronóstico por modelo")
    st.dataframe(tabla.style.format({"Rendimiento 2m": "{:+.2f}%", "Precio ene-2027": "${:,.2f}"}), use_container_width=True)

with tabs[1]:
    st.subheader("Métricas fuera de muestra (walk-forward, con purga)")
    ventana = st.radio("Ventana", ["Completa", "Solo 2025+ (posterior a Chronos)"], horizontal=True)
    met = d["met"] if ventana == "Completa" else d["met25"]
    st.dataframe(met.style.format("{:.4f}").background_gradient(subset=["U_Theil"], cmap="RdYlGn_r"), use_container_width=True)
    st.caption("U de Theil < 1 → mejor que el Random Walk. DM_pvalor < 0.05 → diferencia significativa (Diebold–Mariano).")

    bt = d["bt"]
    modelos = st.multiselect("Modelos a graficar", [c for c in d["met"].index if c in bt.columns],
                             default=["ENSAMBLE", "CHRONOS", "RW"])
    b = bt.copy(); b.index = b.index + pd.offsets.MonthEnd(fin["H_meses"])
    fig = go.Figure()
    if "ENS_lo80" in b:
        fig.add_trace(go.Scatter(x=list(b.index) + list(b.index[::-1]),
                                 y=list(b["precio_t"] * np.exp(b["ENS_hi80"])) + list((b["precio_t"] * np.exp(b["ENS_lo80"]))[::-1]),
                                 fill="toself", fillcolor="rgba(37,99,235,0.15)", line=dict(width=0), name="Conformal 80%"))
    fig.add_trace(go.Scatter(x=b.index, y=b["precio_t"] * np.exp(b["y_real"]), name="Real", line=dict(color="#111", width=2)))
    for m in modelos:
        fig.add_trace(go.Scatter(x=b.index, y=b["precio_t"] * np.exp(b[m]), name=m))
    fig.update_layout(height=450, hovermode="x unified", yaxis_title="USD (pronóstico hecho 2 meses antes)")
    st.plotly_chart(fig, use_container_width=True)
    if d["cob"] is not None:
        st.subheader("Calibración de intervalos")
        st.dataframe(d["cob"].round(1), use_container_width=True)

with tabs[2]:
    s = d["sent"]
    if s is None or s.empty:
        st.info("No hay datos de sentimiento.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=s["fecha"], y=s["tono"], name="Tono comunicado", marker_color="#10b981", yaxis="y"))
        if "tono_outlook" in s:
            fig.add_trace(go.Scatter(x=s["fecha"], y=s["tono_outlook"], name="Tono guía/outlook", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=P.index, y=P, name="META", yaxis="y2", line=dict(color="#999")))
        fig.update_layout(height=450, yaxis=dict(title="P(pos) − P(neg)"),
                          yaxis2=dict(title="USD", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("FinBERT (ProsusAI) sobre cada oración del Exhibit 99.1 de los 8-K de resultados. "
                   "Fecha = presentación ante la SEC → variable punto-en-el-tiempo.")

with tabs[3]:
    c1, c2 = st.columns(2)
    if d["imp"] is not None:
        imp = d["imp"].iloc[:, 0].sort_values().tail(12)
        c1.plotly_chart(go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#6366f1"))
                        .update_layout(title="Importancia global (|SHAP|)", height=450), use_container_width=True)
    if d["sv0"] is not None and len(d["sv0"]):
        sv = d["sv0"].iloc[:, 0]; sv = sv.reindex(sv.abs().sort_values().index).tail(10)
        c2.plotly_chart(go.Figure(go.Bar(x=sv.values, y=sv.index, orientation="h",
                                         marker_color=["#10b981" if v > 0 else "#ef4444" for v in sv.values]))
                        .update_layout(title="¿Qué empuja el pronóstico de ene-2027?", height=450), use_container_width=True)

with tabs[4]:
    if d["dens"] is None or not opt:
        st.info("No hay datos de opciones.")
    else:
        dn = d["dens"]
        fig = go.Figure(go.Scatter(x=dn["K"], y=dn["densidad"], fill="tozeroy", name="Densidad implícita", line=dict(color="#f59e0b")))
        fig.add_vrect(x0=lo80, x1=hi80, fillcolor="#2563eb", opacity=0.12, line_width=0, annotation_text="Nuestro 80%")
        fig.add_vline(x=pron, line_color="#2563eb", annotation_text="Nuestro pronóstico")
        fig.add_vline(x=opt["spot"], line_dash="dot", annotation_text="Spot")
        fig.update_layout(height=450, xaxis_title="Precio META al vencimiento", yaxis_title="Densidad")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Breeden–Litzenberger sobre opciones con vencimiento {opt['vencimiento']}. "
                   "Distribución neutral al riesgo: mide la incertidumbre que descuenta el mercado, no un rendimiento esperado.")
