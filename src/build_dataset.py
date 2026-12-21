import os

import matplotlib
import numpy as np
import pandas as pd
import pymysql
from dotenv import load_dotenv
from pymysql.cursors import DictCursor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

load_dotenv()

# Les mesures avant 21:06 utilisent un autre horodatage (avant correction)
START = "2026-12-19 21:06:00"
PING_SPAN = pd.Timedelta(seconds=3)       # durée d'un ping (10 paquets)
MARGIN_AFTER = pd.Timedelta(seconds=5)    # marge après la fin d'une panne
NUM_COLS = ["latency_min_ms", "latency_avg_ms", "latency_max_ms",
            "jitter_ms", "packet_loss_pct", "available"]


def query(sql):
    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        cursorclass=DictCursor,
    )
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    conn.close()
    return pd.DataFrame(rows)


df = query(f"SELECT ts, target, {', '.join(NUM_COLS)} FROM measurements "
           f"WHERE ts >= '{START}' ORDER BY target, ts")
ev = query(f"SELECT fault_type, start_ts, end_ts, valid FROM fault_events "
           f"WHERE start_ts >= '{START}'")
for c in NUM_COLS:
    df[c] = pd.to_numeric(df[c])
df["ts"] = pd.to_datetime(df["ts"])
ev["start_ts"] = pd.to_datetime(ev["start_ts"])
ev["end_ts"] = pd.to_datetime(ev["end_ts"])
print(f"Mesures chargées : {len(df)} | pannes chargées : {len(ev)} "
      f"(valides : {int(ev['valid'].sum())})")

# --- Étiquetage ---
df["label"] = "normal"
df["keep"] = True
t0, t1 = df["ts"], df["ts"] + PING_SPAN
for _, e in ev.iterrows():
    inside = (t0 >= e.start_ts) & (t1 <= e.end_ts)
    touch = (t1 > e.start_ts - pd.Timedelta(seconds=1)) & \
            (t0 < e.end_ts + MARGIN_AFTER)
    if e.valid == 1:
        df.loc[inside, "label"] = e.fault_type
        df.loc[touch & ~inside, "keep"] = False   # mesures à cheval
    else:
        df.loc[touch, "keep"] = False             # VM suspendue : on écarte

# Trous de collecte (veille) : on écarte les 2 mesures suivant chaque trou
df["gap"] = df.groupby("target")["ts"].diff() > pd.Timedelta(seconds=60)
df["gap2"] = df.groupby("target")["gap"].shift(1, fill_value=False)
df.loc[df["gap"] | df["gap2"], "keep"] = False

# --- Variables glissantes (3 dernières mesures de la même cible) ---
g = df.groupby("target")
df["lat_mean_3"] = g["latency_avg_ms"].transform(
    lambda s: s.rolling(3, min_periods=1).mean())
df["lat_std_3"] = g["latency_avg_ms"].transform(
    lambda s: s.rolling(3, min_periods=2).std()).fillna(0)
df["loss_mean_3"] = g["packet_loss_pct"].transform(
    lambda s: s.rolling(3, min_periods=1).mean())

out = df[df["keep"]].drop(columns=["keep", "gap", "gap2"]).reset_index(drop=True)
out.to_csv("data/dataset.csv", index=False)

print(f"\nMesures écartées : {int((~df['keep']).sum())} | conservées : {len(out)}")
print("\nRépartition des classes :")
print(out["label"].value_counts())
print("\nMédianes par classe :")
print(out.groupby("label")[["latency_avg_ms", "jitter_ms",
                             "packet_loss_pct", "available"]].median().round(2))
print("\nDataset enregistré : data/dataset.csv")

# --- Graphiques ---
os.makedirs("reports", exist_ok=True)
colors = {"normal": "tab:green", "latence_elevee": "tab:orange",
          "perte_paquets": "tab:red", "congestion": "tab:purple",
          "indisponibilite": "black"}

d = out[out["target"] == "8.8.8.8"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for lab, grp in d.groupby("label"):
    a1.scatter(grp["ts"], grp["latency_avg_ms"], s=6, label=lab, color=colors[lab])
    a2.scatter(grp["ts"], grp["packet_loss_pct"], s=6, color=colors[lab])
a1.set_ylabel("Latence moyenne (ms)")
a2.set_ylabel("Perte de paquets (%)")
a1.legend(markerscale=3, ncol=5, fontsize=8)
a1.set_title("Mesures vers 8.8.8.8, colorées par état réseau")
fig.tight_layout()
fig.savefig("reports/timeline_8888.png", dpi=130)

d2 = out[(out["target"] == "1.1.1.1")].dropna(subset=["latency_avg_ms"])
labels = [k for k in colors if k in d2["label"].unique()]
fig2, ax = plt.subplots(figsize=(9, 5))
ax.boxplot([d2[d2["label"] == k]["latency_avg_ms"] for k in labels],
           labels=labels)
ax.set_ylabel("Latence moyenne (ms)")
ax.set_title("Latence vers 1.1.1.1 selon l'état réseau")
plt.xticks(rotation=15)
fig2.tight_layout()
fig2.savefig("reports/boxplot_1111.png", dpi=130)
print("Graphiques : reports/timeline_8888.png, reports/boxplot_1111.png")
