import argparse
import random
import signal
import time
from datetime import datetime, timedelta

from fault_injector import FAULTS, clear, run_fault


def _term(signum, frame):
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--min-fault", type=int, default=60)
    ap.add_argument("--max-fault", type=int, default=180)
    ap.add_argument("--min-pause", type=int, default=120)
    ap.add_argument("--max-pause", type=int, default=300)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _term)
    clear()
    end = datetime.now() + timedelta(hours=args.hours)
    kinds = list(FAULTS.keys())
    count = {k: 0 for k in kinds}
    print(f"Campagne jusqu'à {end:%d/%m %H:%M}")

    try:
        while datetime.now() < end:
            time.sleep(random.randint(args.min_pause, args.max_pause))
            if datetime.now() >= end:
                break
            # on tire parmi les types les moins représentés pour équilibrer
            low = min(count.values())
            kind = random.choice([k for k in kinds if count[k] == low])
            run_fault(kind, random.randint(args.min_fault, args.max_fault))
            count[kind] += 1
    except KeyboardInterrupt:
        print("Interrompue.")
    finally:
        clear()
        print("Bilan :", count)


if __name__ == "__main__":
    main()
