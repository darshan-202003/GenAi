"""
RAG (Retrieval-Augmented Generation) layer for semantic product discovery.
Uses TF-IDF as a lightweight, dependency-free embedding layer.
Can be swapped with sentence-transformers or OpenAI embeddings for production.
"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "rag_index.json")


class ProductRAG:
    """
    TF-IDF based vector store for semantic product search.
    
    In production, replace TfidfVectorizer with:
      - sentence-transformers (all-MiniLM-L6-v2) for dense embeddings
      - OpenAI text-embedding-3-small via Azure OpenAI
    Store embeddings in FAISS, Pinecone, or pgvector.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words="english")
        self.product_matrix = None
        self.product_df = None
        self._build_index()

    def _build_index(self):
        """Build TF-IDF index from product catalog enriched with affinity data."""
        products_path = os.path.join(DATA_DIR, "products.csv")
        affinity_path = os.path.join(DATA_DIR, "product_affinity_scores.csv")

        products = pd.read_csv(products_path)
        affinity = pd.read_csv(affinity_path)

        # Enrich product text with affinity partner names
        top_partners = (
            affinity.sort_values("affinity_score", ascending=False)
            .groupby("product_id_a")
            .apply(lambda g: ", ".join(g["product_id_b"].head(3).tolist()))
            .reset_index()
            .rename(columns={"product_id_a": "product_id", 0: "affinity_partners"})
        )
        products = products.merge(top_partners, on="product_id", how="left")

        # Composite text field for embedding
        products["text"] = (
            products["name"].fillna("") + " "
            + products["category"].fillna("") + " "
            + products["brand"].fillna("") + " "
            + products["description"].fillna("") + " "
            + products["affinity_partners"].fillna("")
        )

        self.product_df = products[products["status"] == "active"].reset_index(drop=True)
        self.product_matrix = self.vectorizer.fit_transform(self.product_df["text"])
        print(f"✓ RAG index built: {len(self.product_df)} products indexed.")

    def semantic_search(self, query: str, top_k: int = 5, min_stock: int = 1) -> list[dict]:
        """
        Retrieve top-k products semantically matching the query.
        Returns list of dicts with product details + similarity score.
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.product_matrix).flatten()

        df = self.product_df.copy()
        df["similarity"] = scores
        df = df[df["stock"] >= min_stock]
        df = df.sort_values("similarity", ascending=False).head(top_k)

        results = []
        for _, row in df.iterrows():
            results.append({
                "product_id":   row["product_id"],
                "name":         row["name"],
                "category":     row["category"],
                "brand":        row["brand"],
                "price":        round(float(row["price"]) * (1 - float(row["discount_pct"]) / 100), 2),
                "original_price": float(row["price"]),
                "discount_pct": int(row["discount_pct"]),
                "rating":       float(row["rating"]),
                "stock":        int(row["stock"]),
                "similarity":   round(float(row["similarity"]), 4),
                "description":  row["description"],
            })
        return results

    def get_similar_products(self, product_id: str, top_k: int = 5) -> list[dict]:
        """Content-based similarity for a given product_id."""
        idx_series = self.product_df[self.product_df["product_id"] == product_id].index
        if idx_series.empty:
            return []
        idx = idx_series[0]
        product_vec = self.product_matrix[idx]
        scores = cosine_similarity(product_vec, self.product_matrix).flatten()
        scores[idx] = 0  # exclude self

        df = self.product_df.copy()
        df["similarity"] = scores
        df = df[df["stock"] > 0]
        df = df.sort_values("similarity", ascending=False).head(top_k)

        return df[["product_id", "name", "category", "price", "rating", "similarity"]].to_dict(orient="records")


# ─── Standalone demo ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    rag = ProductRAG()
    print("\n── Semantic search: 'wireless audio device for gym' ──")
    for r in rag.semantic_search("wireless audio device for gym", top_k=3):
        print(f"  [{r['similarity']:.3f}] {r['name']} ({r['category']}) — ${r['price']}")

    print("\n── Content-based similar products for P0001 ──")
    for r in rag.get_similar_products("P0001", top_k=3):
        print(f"  [{r['similarity']:.3f}] {r['name']}")
