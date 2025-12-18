# This file contains all ML logic
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load data
df = pd.read_excel("data_step2_text_ready.xlsx")

# Create embeddings
embeddings = model.encode(df["combined_text"].tolist(), show_progress_bar=True)

def get_recommendations(user_query, top_k=5):
    query_embedding = model.encode([user_query])
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = df.iloc[top_indices][["Assessment_url"]]

    return results.to_dict(orient="records")
