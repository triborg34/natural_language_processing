from keybert import KeyBERT
from embedding import embedder
kw_model = KeyBERT(embedder)

def extract_keywords(texts, top_n=8):
    if len(texts) < 3:
        return []

    doc = " ".join(texts)

    keywords = kw_model.extract_keywords(
        doc,
        keyphrase_ngram_range=(1, 2),
        stop_words=None,
        top_n=top_n
    )

    return [kw for kw, _ in keywords]