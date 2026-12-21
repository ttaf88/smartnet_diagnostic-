import os
import re
import subprocess
import time
from datetime import datetime

import pymysql
from dotenv import load_dotenv

load_dotenv()

INTERVAL = int(os.getenv("COLLECT_INTERVAL", "10"))


def default_gateway():
    out = subprocess.run(["ip", "route"], capture_output=True, text=True).stdout
    m = re.search(r"default via (\S+)", out)
    return m.group(1) if m else None


def ping(target, count=10):
    p = subprocess.run(
        ["ping", "-c", str(count), "-i", "0.2", "-W", "1", target],
        capture_output=True, text=True,
    )
    out = p.stdout
    loss = re.search(r"([\d.]+)% packet loss", out)
    rtt = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", out)
    loss_pct = float(loss.group(1)) if loss else 100.0
    if rtt:
        mn, avg, mx, mdev = map(float, rtt.groups())
    else:
        mn = avg = mx = mdev = None
    return {
        "target": target,
        "latency_min_ms": mn,
        "latency_avg_ms": avg,
        "latency_max_ms": mx,
        "jitter_ms": mdev,
        "packet_loss_pct": loss_pct,
        "available": int(loss_pct < 100),
    }


def connect():
    return pymysql.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        autocommit=True,
    )


def main():
    targets = ["8.8.8.8", "1.1.1.1"]
    gw = default_gateway()
    if gw:
        targets.append(gw)
    print(f"Cibles : {targets} | intervalle : {INTERVAL}s (Ctrl+C pour arrêter)")

    sql = """INSERT INTO measurements
             (ts, target, latency_min_ms, latency_avg_ms, latency_max_ms,
              jitter_ms, packet_loss_pct, available)
             VALUES (%s,%s,%s,%s,%s,%s,%s,%s)"""
    while True:
        start = time.time()
        try:
            conn = connect()
            with conn.cursor() as cur:
                for t in targets:
                    ts = datetime.now()
                    r = ping(t)
                    cur.execute(sql, (
                        ts, r["target"], r["latency_min_ms"],
                        r["latency_avg_ms"], r["latency_max_ms"], r["jitter_ms"],
                        r["packet_loss_pct"], r["available"],
                    ))
                    print(f"{datetime.now():%H:%M:%S} {t:>15} "
                          f"avg={r['latency_avg_ms']} ms loss={r['packet_loss_pct']}%")
            conn.close()
        except Exception as e:
            print("Erreur :", e)
        time.sleep(max(0, INTERVAL - (time.time() - start)))


if __name__ == "__main__":
    main()
