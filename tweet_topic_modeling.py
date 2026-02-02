"""
Tweet Topic Modeling Pipeline using BERTopic
- SBERT embeddings
- HDBSCAN clustering
- Hierarchical clustering reduction
- c-TF-IDF extraction
- LLM summarization
"""

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic.representation import MaximalMarginalRelevance
import pandas as pd
import numpy as np
from datetime import datetime

# Sample tweet dataset
tweets = [
    {"id": 1, "text": "Bitcoin hits new ATH", "timestamp": "2026-01-07 10:00"},
    {"id": 2, "text": "BTC price correction coming?", "timestamp": "2026-01-07 11:00"},
    {"id": 3, "text": "ETH gas fees are insane", "timestamp": "2026-01-07 11:10"},
    {"id": 4, "text": "Presidential election debate tonight", "timestamp": "2026-01-07 10:20"},
    {"id": 5, "text": "Ethereum merge successful", "timestamp": "2026-01-07 12:00"},
    {"id": 6, "text": "Crypto market bullish signals", "timestamp": "2026-01-07 12:30"},
    {"id": 7, "text": "Election polls showing tight race", "timestamp": "2026-01-07 13:00"},
    {"id": 8, "text": "Bitcoin adoption by major banks", "timestamp": "2026-01-07 14:00"},
    {"id": 9, "text": "Political candidates on climate policy", "timestamp": "2026-01-07 14:30"},
    {"id": 10, "text": "Cryptocurrency regulation updates", "timestamp": "2026-01-07 15:00"},
]

# Convert to DataFrame
df = pd.DataFrame(tweets)
documents = df['text'].tolist()

print("=" * 80)
print("TWEET TOPIC MODELING PIPELINE")
print("=" * 80)
print(f"\nTotal tweets: {len(documents)}\n")

# Step 1: Initialize Sentence-BERT embedding model
print("Step 1: Loading SBERT model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✓ SBERT model loaded\n")

# Step 2: Configure HDBSCAN clustering
print("Step 2: Configuring HDBSCAN...")
hdbscan_model = HDBSCAN(
    min_cluster_size=2,  # Minimum tweets per cluster
    min_samples=1,       # Core points definition
    metric='euclidean',
    cluster_selection_method='eom',  # Excess of Mass
    prediction_data=True
)
print("✓ HDBSCAN configured\n")

# Step 3: Configure c-TF-IDF with custom parameters
print("Step 3: Configuring c-TF-IDF...")
vectorizer_model = CountVectorizer(
    ngram_range=(1, 2),      # Unigrams and bigrams
    stop_words='english',
    min_df=1                 # Minimum document frequency
)

ctfidf_model = ClassTfidfTransformer(
    reduce_frequent_words=True,
    bm25_weighting=False
)
print("✓ c-TF-IDF configured\n")

# Step 4: Optional - MMR for diverse keyword extraction
print("Step 4: Configuring MaximalMarginalRelevance...")
mmr_model = MaximalMarginalRelevance(diversity=0.3)
print("✓ MMR configured\n")

# Step 5: Initialize BERTopic
print("Step 5: Initializing BERTopic...")
topic_model = BERTopic(
    embedding_model=embedding_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    ctfidf_model=ctfidf_model,
    representation_model=mmr_model,
    top_n_words=10,
    language='english',
    calculate_probabilities=True,
    verbose=True
)
print("✓ BERTopic initialized\n")

# Step 6: Fit the model and get topics
print("Step 6: Fitting BERTopic model...")
print("-" * 80)
topics, probabilities = topic_model.fit_transform(documents)
print("-" * 80)
print("✓ Model fitted\n")

# Step 7: Display initial clustering results
print("Step 7: Initial Clustering Results")
print("=" * 80)
df['topic'] = topics
df['probability'] = [prob.max() if isinstance(prob, np.ndarray) else prob for prob in probabilities]

for topic_id in sorted(df['topic'].unique()):
    if topic_id == -1:
        print(f"\n📌 Topic {topic_id} (Outliers):")
    else:
        print(f"\n📌 Topic {topic_id}:")
    
    topic_tweets = df[df['topic'] == topic_id]
    print(f"   Count: {len(topic_tweets)} tweets")
    
    if topic_id != -1:
        topic_info = topic_model.get_topic(topic_id)
        if topic_info:
            keywords = [word for word, _ in topic_info[:5]]
            print(f"   Keywords: {', '.join(keywords)}")
    
    for _, row in topic_tweets.iterrows():
        print(f"   - [{row['id']}] {row['text']}")

# Step 8: Hierarchical topic reduction
print("\n" + "=" * 80)
print("Step 8: Hierarchical Clustering Reduction")
print("=" * 80)

num_topics_before = len(set(topics)) - (1 if -1 in topics else 0)
print(f"Topics before reduction: {num_topics_before}")

if num_topics_before > 2:
    # Reduce to fewer topics using hierarchical clustering
    target_topics = max(2, num_topics_before // 2)
    print(f"Reducing to {target_topics} topics using hierarchical clustering...")
    
    topic_model.reduce_topics(documents, nr_topics=target_topics)
    reduced_topics = topic_model.topics_
    df['reduced_topic'] = reduced_topics
    
    num_topics_after = len(set(reduced_topics)) - (1 if -1 in reduced_topics else 0)
    print(f"✓ Topics after reduction: {num_topics_after}\n")
else:
    print("Skipping reduction (too few topics)\n")
    df['reduced_topic'] = df['topic']
    reduced_topics = topics

# Step 9: Extract c-TF-IDF scores and create LLM input
print("Step 9: Preparing LLM Input with c-TF-IDF")
print("=" * 80)

llm_prompts = []

for topic_id in sorted(df['reduced_topic'].unique()):
    if topic_id == -1:
        continue  # Skip outliers
    
    topic_tweets = df[df['reduced_topic'] == topic_id]
    topic_info = topic_model.get_topic(topic_id)
    
    if not topic_info:
        continue
    
    # Get top keywords with c-TF-IDF scores
    top_keywords = [(word, score) for word, score in topic_info[:10]]
    
    # Prepare tweet texts
    tweet_texts = topic_tweets['text'].tolist()
    
    # Create structured prompt for LLM
    prompt = f"""Analyze the following cluster of tweets:

Topic ID: {topic_id}
Number of tweets: {len(tweet_texts)}

Top Keywords (c-TF-IDF scores):
{chr(10).join([f"  - {word}: {score:.4f}" for word, score in top_keywords])}

Tweets:
{chr(10).join([f"  {i+1}. {text}" for i, text in enumerate(tweet_texts)])}

Task: Provide a concise topic label (3-5 words) and a brief summary (1-2 sentences) that captures the main theme of this tweet cluster.

Output format:
Label: [Your label here]
Summary: [Your summary here]
"""
    
    llm_prompts.append({
        'topic_id': topic_id,
        'num_tweets': len(tweet_texts),
        'keywords': [word for word, _ in top_keywords],
        'ctfidf_scores': {word: score for word, score in top_keywords},
        'tweets': tweet_texts,
        'prompt': prompt
    })
    
    print(f"\n{'='*80}")
    print(f"Topic {topic_id} - LLM Prompt")
    print(f"{'='*80}")
    print(prompt)

# Step 10: Save results
print("\n" + "=" * 80)
print("Step 10: Saving Results")
print("=" * 80)

# Save topic assignments
df.to_csv('tweet_topics.csv', index=False)
print("✓ Saved: tweet_topics.csv")

# Save topic information
topic_info_df = topic_model.get_topic_info()
topic_info_df.to_csv('topic_info.csv', index=False)
print("✓ Saved: topic_info.csv")

# Save LLM prompts
# import json
# with open('llm_prompts.json', 'w') as f:
#     json.dump(llm_prompts, f, indent=2)
# print("✓ Saved: llm_prompts.json")

# print("\n" + "=" * 80)
# print("PIPELINE COMPLETE")
# print("=" * 80)
# print(f"""
# Summary:
# - Total tweets processed: {len(documents)}
# - Initial topics: {num_topics_before}
# - Final topics: {len(set(reduced_topics)) - (1 if -1 in reduced_topics else 0)}
# - LLM prompts generated: {len(llm_prompts)}

# Next steps:
# 1. Review llm_prompts.json for prompts to send to your LLM
# 2. Use the prompts to generate topic labels and summaries
# 3. Analyze tweet_topics.csv for cluster assignments
# """)

# # Example: How to use with an LLM API (pseudocode)
# print("\n" + "=" * 80)
# print("Example: Using with LLM API")
# print("=" * 80)
# print("""
# # Pseudocode for LLM integration:

# import json

# with open('llm_prompts.json', 'r') as f:
#     prompts = json.load(f)

# results = []
# for item in prompts:
#     # Send to your LLM API (e.g., Claude, GPT-4, etc.)
#     response = llm_api.generate(
#         prompt=item['prompt'],
#         max_tokens=200,
#         temperature=0.7
#     )
    
#     results.append({
#         'topic_id': item['topic_id'],
#         'label': extract_label(response),
#         'summary': extract_summary(response),
#         'keywords': item['keywords']
#     })

# # Save LLM-generated summaries
# with open('topic_summaries.json', 'w') as f:
#     json.dump(results, f, indent=2)
# """)
