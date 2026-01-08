from config import TIME_FREQ
import pandas as pd

def detect_trends(df):

    ts = (
        df
        .groupby(["CRT_ID", pd.Grouper(key="timestamp", freq=TIME_FREQ)])
        .size()
        .reset_index(name="count")
    )

    trends = []

    for crt, g in ts.groupby("CRT_ID"):
        g = g.sort_values("timestamp")

        if len(g) < 2:
            continue

        prev = g.iloc[-2]["count"]
        curr = g.iloc[-1]["count"]

        growth = (curr - prev) / max(prev, 1)

        if growth > 0.5:
            label = "TRENDING"
        elif growth > 0.1:
            label = "RISING"
        else:
            label = "STABLE"

        trends.append({
            "CRT_ID": crt,
            "prev_count": prev,
            "curr_count": curr,
            "growth": round(growth, 2),
            "trend": label
        })

    return trends