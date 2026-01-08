from sklearn.cluster import AgglomerativeClustering
from config import CRT_DISTANCE, SUB_DISTANCE, MIN_SUB_CLUSTER_SIZE

def hac_cluster(embeddings, distance):
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance,
        metric="cosine",
        linkage="average"
    )
    return model.fit_predict(embeddings)

def cluster_level_1(embeddings):
    return hac_cluster(embeddings, CRT_DISTANCE)

def cluster_level_2(embeddings, crt_labels):
    sub_labels = [-1] * len(crt_labels)

    for crt in set(crt_labels):
        idx = [i for i, c in enumerate(crt_labels) if c == crt]

        if len(idx) < MIN_SUB_CLUSTER_SIZE:
            continue

        sub_emb = embeddings[idx]
        labels = hac_cluster(sub_emb, SUB_DISTANCE)

        for i, lbl in zip(idx, labels):
            sub_labels[i] = lbl

    return sub_labels
