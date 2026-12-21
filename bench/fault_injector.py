import argparse
import os
import subprocess
import time
from datetime import datetime

import pymysql
from dotenv import load_dotenv

load_dotenv()
IFACE = os.getenv("NET_IFACE", "ens33")

FAULTS = {
    "latence_elevee": "delay 150ms 10ms",
    "perte_paquets": "loss 20%",
    "congestion": "delay 80ms 40ms loss 5%",
    "indisponibilite": "loss 100%",
}


def sh(cmd, check=True):
    return subprocess.run(cmd, shell=True, check=check,
                          capture_output=True, text=True)


def clear():
    sh(f"tc qdisc del dev {IFACE} root", check=False)


def setup(netem_args):
    clear()
    sh(f"tc qdisc add dev {IFACE} root handle 1: prio bands 3 "
       f"priomap 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1")
    sh(f"tc qdisc add dev {IFACE} parent 1:3 handle 30: netem {netem_args}")
    # Seul le trafic ICMP (protocole 1) passe par la bande dégradée
    sh(f"tc filter add dev {IFACE} protocol ip parent 1:0 prio 3 "
       f"u32 match ip protocol 1 0xff flowid 1:3")


def log_event(kind, start, end, params, valid):
    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        autocommit=True,
    )
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO fault_events (fault_type, start_ts, end_ts, params, valid) "
            "VALUES (%s,%s,%s,%s,%s)", (kind, start, end, params, valid))
    conn.close()


def run_fault(kind, duration):
    params = FAULTS[kind]
    start = datetime.now()
    print(f"{start:%H:%M:%S} DEBUT {kind} ({params}) pendant {duration}s")
    setup(params)
    try:
        time.sleep(duration)
    finally:
        clear()
        end = datetime.now()
        elapsed = (end - start).total_seconds()
        # Une durée réelle très supérieure à la durée prévue = VM suspendue
        valid = 1 if elapsed <= duration + 15 else 0
        log_event(kind, start, end, params, valid)
        flag = "" if valid else " [INVALIDE : VM suspendue ?]"
        print(f"{end:%H:%M:%S} FIN {kind} - règles tc supprimées{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", choices=FAULTS.keys(), required=True)
    ap.add_argument("--duration", type=int, default=60)
    args = ap.parse_args()
    run_fault(args.fault, args.duration)
