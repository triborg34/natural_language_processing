from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

# _model = None

# def get_embedder():
#     global _model
#     if _model is None:
#         _model = SentenceTransformer(EMBEDDING_MODEL)
#     return _model

# def embed_texts(texts):
#     model = get_embedder()
#     return model.encode(texts, show_progress_bar=True)


embedder = SentenceTransformer(EMBEDDING_MODEL)

def embed(texts):
    return embedder.encode(texts, show_progress_bar=False)