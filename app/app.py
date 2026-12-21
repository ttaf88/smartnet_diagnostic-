import io
import os
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import features  # noqa: E402

st.set_page_config(page_title="SmartNet Diagnostic", page_icon="📡", layout="wide")

ETAT_FR = {"normal": "Normal", "latence_elevee": "Latence élevée",
           "perte_paquets": "Pertes de paquets", "congestion": "Congestion",
           "indisponibilite": "Indisponibilité"}
COLORS = {"Normal": "#2ca02c", "Latence élevée": "#ff7f0e",
          "Pertes de paquets": "#d62728", "Congestion": "#9467bd",
          "Indisponibilité": "#000000"}
SEVERITE = {"Indisponibilité": "Critique", "Congestion": "Élevée",
            "Latence élevée": "Moyenne", "Pertes de paquets": "Moyenne",
            "Normal": "Faible (anomalie statistique)"}
NUM = ["latency_min_ms", "latency_avg_ms", "latency_max_ms", "jitter_ms",
       "packet_loss_pct", "available"]


@st.cache_resource
def load_models():
    art = joblib.load(os.path.join(ROOT, "models", "smartnet_models.joblib"))
    base = (pd.Series(art["baseline_latency"]), pd.Series(art["baseline_jitter"]))
    return art, base


@st.cache_data
def load_demo():
    return pd.read_csv(os.path.join(ROOT, "data", "dataset.csv"), parse_dates=["ts"])


def add_rolling(df):
    df = df.sort_values(["target", "ts"]).copy()
    g = df.groupby("target")
    df["lat_mean_3"] = g["latency_avg_ms"].transform(
        lambda s: s.rolling(3, min_periods=1).mean())
    df["lat_std_3"] = g["latency_avg_ms"].transform(
        lambda s: s.rolling(3, min_periods=2).std()).fillna(0)
    df["loss_mean_3"] = g["packet_loss_pct"].transform(
        lambda s: s.rolling(3, min_periods=1).mean())
    return df


@st.cache_data(ttl=30)
def load_mysql(hours):
    import pymysql
    from dotenv import load_dotenv
    from pymysql.cursors import DictCursor
    load_dotenv(os.path.join(ROOT, ".env"))
    conn = pymysql.connect(host=os.getenv("DB_HOST", "localhost"),
                           user=os.getenv("DB_USER"), password=os.getenv("DB_PASSWORD"),
                           database=os.getenv("DB_NAME"), cursorclass=DictCursor)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT ts, target, {', '.join(NUM)} FROM measurements "
            "WHERE ts >= (SELECT MAX(ts) FROM measurements) - INTERVAL %s HOUR "
            "ORDER BY target, ts", (hours,))
        df = pd.DataFrame(cur.fetchall())
    conn.close()
    for c in NUM:
        df[c] = pd.to_numeric(df[c])
    df["ts"] = pd.to_datetime(df["ts"])
    return add_rolling(df)


def diagnose(df, art, base):
    X = features(df, base)[art["features"]]
    out = df.copy()
    out["etat"] = pd.Series(art["rf"].predict(X), index=df.index).map(ETAT_FR)
    out["score_anomalie"] = -art["ocsvm"].score_samples(X)
    out["anomalie"] = out["score_anomalie"] > art["ocsvm_threshold"]
    return out


def to_excel(d, alerts):
    buf = io.BytesIO()
    summary = d.groupby(["target", "etat"]).size().unstack(fill_value=0)
    cols = ["ts", "target", "latency_avg_ms", "jitter_ms", "packet_loss_pct",
            "available", "etat", "anomalie", "score_anomalie"]
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="Résumé")
        alerts.to_excel(w, sheet_name="Alertes", index=False)
        d[cols].to_excel(w, sheet_name="Mesures", index=False)
    return buf.getvalue()


# ---------------- Interface ----------------
st.title("📡 SmartNet Diagnostic")
st.caption("Surveillance, détection d'anomalies et diagnostic des performances réseau par Machine Learning")

art, base = load_models()

source = st.sidebar.radio("Source de données",
                          ["Démo (jeu de données enregistré)", "MySQL (en direct)"])
if source.startswith("Démo"):
    raw = load_demo()
    st.info("Mode démo : jeu de données collecté sur une VM de test (pannes simulées "
            "avec tc netem). Ces données ont servi à entraîner les modèles, les "
            "résultats affichés sont donc illustratifs.")
else:
    hours = st.sidebar.slider("Fenêtre (heures avant la dernière mesure)", 1, 24, 3)
    try:
        raw = load_mysql(hours)
    except Exception as e:
        st.error(f"Connexion MySQL impossible : {e}")
        st.stop()

targets = sorted(raw["target"].unique())
sel = st.sidebar.multiselect("Cibles surveillées", targets, default=targets)
d = diagnose(raw[raw["target"].isin(sel)], art, base).sort_values("ts")
if d.empty:
    st.warning("Aucune donnée pour cette sélection.")
    st.stop()

alerts = d[(d["etat"] != "Normal") | d["anomalie"]].copy()
alerts["gravité"] = alerts["etat"].map(SEVERITE)
alerts = alerts.sort_values("ts", ascending=False)

st.subheader("État actuel")
last = d.groupby("target").tail(1)
cols = st.columns(max(len(last), 1))
for c, (_, r) in zip(cols, last.iterrows()):
    lat = "pas de réponse" if pd.isna(r["latency_avg_ms"]) else f"{r['latency_avg_ms']:.1f} ms"
    c.metric(r["target"], r["etat"])
    c.caption(f"Latence : {lat}")

k1, k2, k3 = st.columns(3)
k1.metric("Mesures analysées", f"{len(d):,}")
k2.metric("Disponibilité", f"{d['available'].mean() * 100:.1f} %")
k3.metric("Alertes", f"{len(alerts):,}")

tab1, tab2, tab3, tab4 = st.tabs(["Performances", "Diagnostic", "Alertes", "Export"])

with tab1:
    fig = px.line(d, x="ts", y="latency_avg_ms", color="target", facet_row="target",
                  labels={"latency_avg_ms": "Latence (ms)", "ts": "Temps"},
                  title="Latence moyenne par cible")
    fig.update_yaxes(matches=None)
    fig.update_layout(showlegend=False, height=220 * len(sel) + 100)
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.scatter(d, x="ts", y="packet_loss_pct", color="etat",
                      color_discrete_map=COLORS, title="Perte de paquets (%)",
                      labels={"packet_loss_pct": "Perte (%)", "ts": "Temps"})
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    fig3 = px.scatter(d, x="ts", y="target", color="etat", color_discrete_map=COLORS,
                      title="État du réseau diagnostiqué par le Random Forest")
    st.plotly_chart(fig3, use_container_width=True)
    dist = d["etat"].value_counts().rename_axis("État").reset_index(name="Mesures")
    fig4 = px.bar(dist, x="État", y="Mesures", color="État", color_discrete_map=COLORS)
    st.plotly_chart(fig4, use_container_width=True)

with tab3:
    st.write(f"**{len(alerts):,} alertes** (état anormal diagnostiqué ou anomalie détectée par le One-Class SVM)")
    show = alerts[["ts", "target", "etat", "gravité", "latency_avg_ms",
                   "packet_loss_pct", "score_anomalie"]].head(500)
    st.dataframe(show, use_container_width=True, hide_index=True)

with tab4:
    st.download_button("📥 Télécharger le rapport Excel", to_excel(d, alerts),
                       file_name="smartnet_rapport.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
