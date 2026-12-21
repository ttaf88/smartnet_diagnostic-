import pandas as pd

ORDER = ["normal", "latence_elevee", "perte_paquets", "congestion", "indisponibilite"]


def load_dataset(path="data/dataset.csv"):
    df = pd.read_csv(path, parse_dates=["ts"])
    df = df[df["latency_avg_ms"].fillna(0) < 2000]
    return df.sort_values("ts").reset_index(drop=True)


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

