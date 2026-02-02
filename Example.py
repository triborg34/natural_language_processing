import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN

# 1. Load data
df = pd.read_csv('tweets.csv')
documents = df['text'].tolist()

# 2. Configure models
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
hdbscan_model = HDBSCAN(min_cluster_size=5)

# 3. Fit topic model
topic_model = BERTopic(
    embedding_model=embedding_model,
    hdbscan_model=hdbscan_model,
    verbose=True
)
topics, probs = topic_model.fit_transform(documents)

# 4. Reduce topics if needed
topic_model.reduce_topics(documents, nr_topics=10)

# 5. Get topic info
df['topic'] = topic_model.topics_
topic_info = topic_model.get_topic_info()

# 6. Generate LLM prompts
for topic_id in topic_info['Topic']:
    if topic_id == -1:
        continue
    
    topic_data = topic_model.get_topic(topic_id)
    keywords = [word for word, _ in topic_data[:10]]
    topic_docs = df[df['topic'] == topic_id]['text'].tolist()
    
    prompt = f"""
    Keywords: {', '.join(keywords)}
    Sample tweets: {topic_docs[:5]}
    
    Generate a topic label and summary.
    """
    
    # Send to LLM API
    # response = claude_api.generate(prompt)

# 7. Save results
topic_model.save("my_topic_model")
df.to_csv('tweets_with_topics.csv', index=False)