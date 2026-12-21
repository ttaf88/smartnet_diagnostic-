import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common import baselines, features, load_dataset

df = load_dataset()
base = baselines(df)
X = features(df, base)
y = df["label"].values

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                            random_state=42, n_jobs=-1).fit(X, y)

X_norm = X[y == "normal"]
ocsvm = make_pipeline(StandardScaler(), OneClassSVM(nu=0.05)).fit(X_norm)
thr = float(np.percentile(-ocsvm.score_samples(X_norm), 99))

os.makedirs("models", exist_ok=True)
joblib.dump({
    "rf": rf,
    "ocsvm": ocsvm,
    "ocsvm_threshold": thr,
    "baseline_latency": base[0].to_dict(),
    "baseline_jitter": base[1].to_dict(),
    "features": list(X.columns),
}, "models/smartnet_models.joblib")
print("Modèles sauvegardés : models/smartnet_models.joblib")
print("Références de latence par cible :", base[0].round(2).to_dict())
