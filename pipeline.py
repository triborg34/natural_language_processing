import pandas as pd

from clustering import hac_cluster,cluster_level_2
from config import CRT_DISTANCE, MIN_SUB_CLUSTER_SIZE, SUB_DISTANCE
from embedding import embed
from keywords import extract_keywords
from preprocess import clean_text
from trend_detection import detect_trends



def run_pipeline(tweets):
    """
    tweets: list of dict
      { id, text, timestamp }
    """

    df = pd.DataFrame(tweets)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["clean_text"] = df["text"].apply(clean_text)

    # ---------- Embedding ----------
    embeddings = embed(df["clean_text"].tolist())

    # ---------- Level 1: CRT ----------
    df["crt_label"] = hac_cluster(embeddings, CRT_DISTANCE)
    df["CRT_ID"] = df["crt_label"].apply(lambda x: f"CRT-{x:03d}")

    # ---------- Level 2: SUB ----------
    df["SUB_ID"] = None

    for crt in df["crt_label"].unique():
        subset = df[df["crt_label"] == crt]

        if len(subset) < MIN_SUB_CLUSTER_SIZE:
            df.loc[subset.index, "SUB_ID"] = f"CRT-{crt:03d}-SINGLE"
            continue

        sub_embeddings = embeddings[subset.index]
        sub_labels = hac_cluster(sub_embeddings, SUB_DISTANCE)

        for idx, lbl in zip(subset.index, sub_labels):
            df.loc[idx, "SUB_ID"] = f"CRT-{crt:03d}-SUB-{lbl:02d}"

    # ---------- Keywords ----------
    crt_keywords = {}
    sub_keywords = {}

    for crt in df["CRT_ID"].unique():
        texts = df[df["CRT_ID"] == crt]["clean_text"].tolist()
        crt_keywords[crt] = extract_keywords(texts)

    for (crt, sub), g in df.groupby(["CRT_ID", "SUB_ID"]):
        sub_keywords[sub] = extract_keywords(g["clean_text"].tolist(), top_n=5)

    # ---------- Trends ----------
    trends = detect_trends(df)

    return {
        "data": df,
        "crt_keywords": crt_keywords,
        "sub_keywords": sub_keywords,
        "trends": trends
    }