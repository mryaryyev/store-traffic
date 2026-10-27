"""Fill data/demo.db with one week of realistic fake traffic for the dashboard demo.

Pattern: store open during OPEN_HOUR-CLOSE_HOUR (counter/config.py), lunch (12-14)
and evening (17-19) peaks, weekends busier. Exits follow entries after a 5-40 minute stay.
"""
import random
from datetime import datetime, timedelta

from counter import config, storage

HOURLY_WEIGHT = {9: 3, 10: 5, 11: 7, 12: 12, 13: 13, 14: 8, 15: 6,
                 16: 7, 17: 11, 18: 14, 19: 10, 20: 6, 21: 3}


def main(days=7, seed=42):
    random.seed(seed)
    config.DEMO_DB_PATH.unlink(missing_ok=True)
    conn = storage.connect(config.DEMO_DB_PATH)
    now = datetime.now()
    start = (now - timedelta(days=days - 1)).replace(hour=0,
                                                     minute=0, second=0, microsecond=0)

    rows = []
    for d in range(days):
        day = start + timedelta(days=d)
        weekend = 1.4 if day.weekday() >= 5 else 1.0
        for hour, weight in HOURLY_WEIGHT.items():
            if not config.OPEN_HOUR <= hour < config.CLOSE_HOUR:
                continue
            visitors = int(random.gauss(weight * 2.5 * weekend, 3))
            for _ in range(max(visitors, 0)):
                t_in = day + timedelta(hours=hour,
                                       seconds=random.randint(0, 3599))
                if t_in > now:
                    continue
                rows.append(
                    (t_in.isoformat(timespec="seconds"), "door1", "in"))
                t_out = t_in + timedelta(minutes=random.randint(5, 40))
                if t_out <= now:
                    rows.append(
                        (t_out.isoformat(timespec="seconds"), "door1-out", "out"))

    conn.executemany(
        "INSERT INTO events (ts, camera_id, direction) VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()
    print(f"Wrote {len(rows)} demo events to {config.DEMO_DB_PATH}")


if __name__ == "__main__":
    main()
