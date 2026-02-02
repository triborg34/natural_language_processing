# Tweet Topic Modeling Pipeline

A complete pipeline for clustering tweets using **BERTopic** with SBERT embeddings, HDBSCAN clustering, hierarchical reduction, c-TF-IDF keyword extraction, and LLM-powered summarization.

## 📋 Overview

This pipeline implements a state-of-the-art topic modeling workflow:

```
Tweets → SBERT Embeddings → HDBSCAN Clustering → c-TF-IDF Keywords → HAC Reduction → LLM Summaries
```

### Components

1. **SBERT (Sentence-BERT)**: Converts tweets into semantic embeddings
2. **HDBSCAN**: Density-based clustering for topic discovery
3. **c-TF-IDF**: Class-based TF-IDF for distinctive keyword extraction
4. **HAC (Hierarchical Agglomerative Clustering)**: Optional topic merging
5. **LLM Integration**: Generate human-readable topic labels and summaries

## 🚀 Quick Start

### Installation

```bash
pip install bertopic sentence-transformers hdbscan scikit-learn pandas numpy
```

### Basic Usage

```python
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN

# Your tweet data
tweets = ["Bitcoin hits new ATH", "ETH gas fees rising", ...]

# Initialize models
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
hdbscan_model = HDBSCAN(min_cluster_size=2, metric='euclidean')

# Create and fit topic model
topic_model = BERTopic(
    embedding_model=embedding_model,
    hdbscan_model=hdbscan_model
)

topics, probabilities = topic_model.fit_transform(tweets)

# Get topic information
topic_info = topic_model.get_topic_info()
print(topic_info)
```

## 📊 Pipeline Components Explained

### 1. SBERT Embeddings

**What it does**: Converts text into dense semantic vectors (384 dimensions)

**Why it matters**: 
- Captures semantic similarity better than traditional methods
- "Bitcoin" and "BTC" are understood as related
- Works well with short text like tweets

**Configuration**:
```python
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
# Alternatives: 'all-mpnet-base-v2' (higher quality, slower)
```

### 2. HDBSCAN Clustering

**What it does**: Groups semantically similar tweets without requiring you to specify number of clusters

**Why it matters**:
- Automatically finds the right number of topics
- Handles noise/outliers (assigns them to topic -1)
- Density-based, works well with varying cluster sizes

**Configuration**:
```python
hdbscan_model = HDBSCAN(
    min_cluster_size=2,      # Minimum tweets per topic
    min_samples=1,           # Core point definition
    metric='euclidean',      # Distance metric
    cluster_selection_method='eom'  # Excess of Mass
)
```

**Parameter tuning**:
- **min_cluster_size**: Increase for fewer, larger topics; decrease for more granular topics
- **min_samples**: Higher values = more conservative clustering
- **metric**: 'euclidean' (default), 'cosine', 'manhattan'

### 3. c-TF-IDF (Class-based TF-IDF)

**What it does**: Identifies the most distinctive keywords for each topic cluster

**Why it matters**:
- Traditional TF-IDF: Important words in a document
- c-TF-IDF: Important words that distinguish a topic from others
- Keywords like "bitcoin", "ethereum" score high for crypto topic

**Formula**:
```
c-TF-IDF = tf(t,c) × log(N / df(t))

where:
- tf(t,c) = frequency of term t in class c (all docs in topic)
- N = total number of documents
- df(t) = number of classes containing term t
```

**Configuration**:
```python
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.vectorizers import ClassTfidfTransformer

vectorizer_model = CountVectorizer(
    ngram_range=(1, 2),      # Unigrams and bigrams
    stop_words='english',
    min_df=1
)

ctfidf_model = ClassTfidfTransformer(
    reduce_frequent_words=True
)
```

### 4. Hierarchical Topic Reduction

**What it does**: Merges similar topics hierarchically

**Why it matters**:
- Initial clustering might create too many fine-grained topics
- HAC merges "Bitcoin price" and "BTC trading" into "Cryptocurrency"
- You control the granularity

**Usage**:
```python
# Reduce to 5 topics
topic_model.reduce_topics(documents, nr_topics=5)

# Or reduce by similarity threshold
topic_model.reduce_outliers(documents, topics, strategy="distributions")
```

### 5. LLM Integration

**What it does**: Uses large language models to generate human-readable summaries

**Prompt structure**:
```python
prompt = f"""
Topic ID: {topic_id}
Keywords: {keywords}
Tweets: {tweets}

Task: Provide a label (3-5 words) and summary (1-2 sentences).
"""
```

**LLM options**:
- Claude API (Anthropic)
- GPT-4 (OpenAI)
- Local models (Llama, Mistral)

## 🔧 Advanced Configuration

### Full BERTopic Initialization

```python
from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.vectorizers import ClassTfidfTransformer

# Embeddings
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Clustering
hdbscan_model = HDBSCAN(
    min_cluster_size=3,
    min_samples=2,
    metric='euclidean',
    cluster_selection_method='eom',
    prediction_data=True
)

# Vectorization
vectorizer_model = CountVectorizer(
    ngram_range=(1, 3),
    stop_words='english',
    min_df=2,
    max_df=0.95
)

# c-TF-IDF
ctfidf_model = ClassTfidfTransformer(
    reduce_frequent_words=True,
    bm25_weighting=False
)

# Diverse keyword selection
mmr_model = MaximalMarginalRelevance(diversity=0.3)

# Complete model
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
```

### Working with Large Datasets

```python
# For 100k+ tweets
topic_model = BERTopic(
    embedding_model=embedding_model,
    hdbscan_model=hdbscan_model,
    low_memory=True,          # Reduces memory usage
    calculate_probabilities=False  # Skip probability calculation
)

# Use partial fit for streaming data
for batch in tweet_batches:
    topic_model.partial_fit(batch)
```

## 📈 Visualization

```python
# Topic distribution
topic_model.visualize_barchart(top_n_topics=10)

# Topic similarity
topic_model.visualize_topics()

# Documents in 2D
topic_model.visualize_documents(tweets)

# Hierarchical clustering
topic_model.visualize_hierarchy()

# Topic over time (if you have timestamps)
topic_model.visualize_topics_over_time(
    topics_over_time,
    topics=[0, 1, 2]
)
```

## 🎯 Complete Example

```python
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
```

## 🔍 Troubleshooting

### Too many topics?
- Increase `min_cluster_size` in HDBSCAN
- Use topic reduction: `reduce_topics(docs, nr_topics=X)`

### Topics not meaningful?
- Try different embedding models
- Adjust `ngram_range` in vectorizer
- Use MMR for keyword diversity

### Performance issues?
- Set `low_memory=True`
- Use smaller embedding model
- Process in batches

### Many outliers (topic -1)?
- Decrease `min_cluster_size`
- Lower `min_samples`
- Use outlier reduction: `reduce_outliers()`

## 📚 Additional Resources

- [BERTopic Documentation](https://maartengr.github.io/BERTopic/)
- [HDBSCAN Guide](https://hdbscan.readthedocs.io/)
- [Sentence Transformers](https://www.sbert.net/)

## 📄 License

MIT License - feel free to use in your projects!
