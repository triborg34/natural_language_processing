# from sentence_transformers import SentenceTransformer
# sentences = ["This is an example sentence", "Each sentence is converted"]

# model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
# embeddings = model.encode(sentences)
# print(embeddings)


from preprocess import clean_text
from embedding import embed
from clustering import hac_cluster
from labeling import make_crt_id, make_sub_id
from keywords import extract_keywords
from trend_detection import detect_trends
from summarization import summarize
import pandas as pd

# -------------------------------
# CONFIG
# -------------------------------
CRT_DISTANCE = 1.0
SUB_DISTANCE = 0.7
MIN_SUB_CLUSTER_SIZE = 2
TIME_FREQ = "1H"

# -------------------------------
# RUN PIPELINE
# -------------------------------
def run_pipeline(tweets):
    """
    tweets: list of dict {id, text, timestamp}
    """

    df = pd.DataFrame(tweets)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["clean_text"] = df["text"].apply(clean_text)

    # ---------- Embedding ----------
    embeddings = embed(df["clean_text"].tolist())

    # ---------- Level 1: CRT ----------
    df["crt_label"] = hac_cluster(embeddings, CRT_DISTANCE)
    df["CRT_ID"] = df["crt_label"].apply(lambda x: make_crt_id(x))

    # ---------- Level 2: SUB ----------
    df["SUB_ID"] = None

    for crt in df["crt_label"].unique():
        subset = df[df["crt_label"] == crt]

        if len(subset) < MIN_SUB_CLUSTER_SIZE:
            df.loc[subset.index, "SUB_ID"] = f"{make_crt_id(crt)}-SINGLE"
            continue

        sub_embeddings = embeddings[subset.index]
        sub_labels = hac_cluster(sub_embeddings, SUB_DISTANCE)

        for idx, lbl in zip(subset.index, sub_labels):
            df.loc[idx, "SUB_ID"] = make_sub_id(crt, lbl)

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

    # ---------- Summarization ----------
    # Placeholder: بعداً می‌توان GPT / T5 / Pegasus وصل کرد
    df["summary"] = df.groupby("SUB_ID")["clean_text"].transform(lambda x: summarize(list(x)))

    return {
        "data": df,
        "crt_keywords": crt_keywords,
        "sub_keywords": sub_keywords,
        "trends": trends
    }

# -------------------------------
# EXAMPLE EXECUTION
# -------------------------------
if __name__ == "__main__":
    tweets = [
        {"id": 1, "text": "Bitcoin hits new ATH", "timestamp": "2026-01-07 10:00"},
        {"id": 2, "text": "BTC price correction coming?", "timestamp": "2026-01-07 11:00"},
        {"id": 3, "text": "ETH gas fees are insane", "timestamp": "2026-01-07 11:10"},
        {"id": 4, "text": "Presidential election debate tonight", "timestamp": "2026-01-07 10:20"},
    ]

    result = run_pipeline(tweets)

    print(result["data"][["text", "CRT_ID", "SUB_ID", "summary"]])
    print("\nCRT Keywords:", result["crt_keywords"])
    print("\nSUB Keywords:", result["sub_keywords"])
    print("\nTrends:", result["trends"])
