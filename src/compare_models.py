import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, classification_report,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ORDER = ["normal", "latence_elevee", "perte_paquets", "congestion", "indisponibilite"]

df = pd.read_csv("data/dataset.csv", parse_dates=["ts"])
# On écarte les gels de la VM (latences aberrantes de plusieurs secondes)
df = df[df["latency_avg_ms"].fillna(0) < 2000].sort_values("ts").reset_index(drop=True)

# Épisode = période continue dans le même état (toutes cibles confondues)
new_ep = (df["label"] != df["label"].shift()) | (df["ts"].diff() > pd.Timedelta(seconds=30))
df["episode"] = new_ep.cumsum()
y = df["label"].values
y_bin = (df["label"] != "normal").astype(int).values
print(f"{len(df)} mesures, {df['episode'].nunique()} épisodes")


def baselines(train):
    n = train[train["label"] == "normal"]
    return (n.groupby("target")["latency_avg_ms"].median(),
            n.groupby("target")["jitter_ms"].median().clip(lower=1.0))


def features(d, base):
    b = d["target"].map(base[0]).clip(lower=5.0)
    bj = d["target"].map(base[1])
    X = pd.DataFrame(index=d.index)
    X["lat_avg"] = d["latency_avg_ms"] / b
    X["lat_max"] = d["latency_max_ms"] / b
    X["jitter"] = d["jitter_ms"] / bj
    X["lat_mean_3"] = d["lat_mean_3"] / b
    X["lat_std_3"] = d["lat_std_3"] / b
    X["loss"] = d["packet_loss_pct"]
    X["loss_mean_3"] = d["loss_mean_3"]
    X["available"] = d["available"]
    return X.fillna(0)


supervised = {
    "Régression logistique": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(random_state=42),
}
anomaly = {
    "Isolation Forest": lambda: IsolationForest(n_estimators=300, random_state=42),
    "One-Class SVM": lambda: make_pipeline(StandardScaler(), OneClassSVM(nu=0.05)),
    "Local Outlier Factor": lambda: make_pipeline(
        StandardScaler(), LocalOutlierFactor(n_neighbors=35, novelty=True)),
}

folds = list(GroupKFold(n_splits=5).split(df, y, df["episode"]))
oof = {k: np.empty(len(df), dtype=object) for k in supervised}
pred_an = {k: np.zeros(len(df), dtype=int) for k in anomaly}
auc = {k: [] for k in anomaly}
ap = {k: [] for k in anomaly}

for tr, te in folds:
    d_tr, d_te = df.iloc[tr], df.iloc[te]
    base = baselines(d_tr)
    X_tr, X_te = features(d_tr, base), features(d_te, base)
    for name, make in supervised.items():
        m = make().fit(X_tr, y[tr])
        oof[name][te] = m.predict(X_te)
    X_norm = X_tr[y[tr] == "normal"]
    for name, make in anomaly.items():
        m = make().fit(X_norm)
        thr = np.percentile(-m.score_samples(X_norm), 99)  # ~5 % de fausses alertes
        s_te = -m.score_samples(X_te)
        pred_an[name][te] = (s_te > thr).astype(int)
        if len(set(y_bin[te])) == 2:
            auc[name].append(roc_auc_score(y_bin[te], s_te))
            ap[name].append(average_precision_score(y_bin[te], s_te))

# --- Résultats diagnostic ---
rows = []
for name in supervised:
    f1s = [f1_score(y[te], oof[name][te], average="macro") for _, te in folds]
    rows.append({"Modèle": name,
                 "Accuracy": round(accuracy_score(y, oof[name]), 3),
                 "F1 macro": round(f1_score(y, oof[name], average="macro"), 3),
                 "F1 macro (moy. des 5 plis)": f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}"})
res_sup = pd.DataFrame(rows).sort_values("F1 macro", ascending=False)
print("\n=== DIAGNOSTIC (classification des 5 états) ===")
print(res_sup.to_string(index=False))
res_sup.to_csv("reports/resultats_diagnostic.csv", index=False)

best = res_sup.iloc[0]["Modèle"]
print(f"\nMeilleur modèle : {best}\n")
print(classification_report(y, oof[best], labels=ORDER, digits=3))
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay.from_predictions(y, oof[best], labels=ORDER, normalize="true",
                                        values_format=".2f", xticks_rotation=20, ax=ax)
ax.set_title(f"Matrice de confusion normalisée - {best}")
fig.tight_layout()
fig.savefig("reports/confusion_matrix.png", dpi=130)

# --- Résultats anomalies ---
rows = []
for name in anomaly:
    rows.append({"Modèle": name,
                 "Précision": round(precision_score(y_bin, pred_an[name]), 3),
                 "Rappel": round(recall_score(y_bin, pred_an[name]), 3),
                 "F1": round(f1_score(y_bin, pred_an[name]), 3),
                 "ROC-AUC": round(float(np.mean(auc[name])), 3),
                 "PR-AUC": round(float(np.mean(ap[name])), 3)})
res_an = pd.DataFrame(rows).sort_values("F1", ascending=False)
print("\n=== DÉTECTION D'ANOMALIES (normal vs anormal) ===")
print(res_an.to_string(index=False))
res_an.to_csv("reports/resultats_anomalies.csv", index=False)

# --- Importance des variables (Random Forest sur tout le jeu) ---
base_all = baselines(df)
rf = supervised["Random Forest"]().fit(features(df, base_all), y)
imp = pd.Series(rf.feature_importances_, index=features(df, base_all).columns)
print("\nImportance des variables (Random Forest) :")
print(imp.sort_values(ascending=False).round(3).to_string())
print("\nFichiers : reports/resultats_diagnostic.csv, resultats_anomalies.csv, confusion_matrix.png")
