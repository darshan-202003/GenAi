"""
Data Store — loads all CSV files and exposes query helpers used by agent tools.
All queries run against in-memory DataFrames (no external DB required).
"""

import os
import pandas as pd
import numpy as np
from typing import Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


class DataStore:
    """Central data store for all retail CSV datasets."""

    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir
        self._load_all()

    def _load_all(self):
        self.products    = pd.read_csv(os.path.join(self.data_dir, "products.csv"))
        self.customers   = pd.read_csv(os.path.join(self.data_dir, "customers.csv"))
        self.orders      = pd.read_csv(os.path.join(self.data_dir, "orders.csv"))
        self.order_items = pd.read_csv(os.path.join(self.data_dir, "order_items.csv"))
        self.interactions = pd.read_csv(os.path.join(self.data_dir, "customer_interactions.csv"))
        self.sessions    = pd.read_csv(os.path.join(self.data_dir, "browsing_session_summaries.csv"))
        self.affinity    = pd.read_csv(os.path.join(self.data_dir, "product_affinity_scores.csv"))
        print("✓ All datasets loaded.")

    # ── Product Queries ──────────────────────────────────────────────────────

    def search_products(
        self,
        query: str = "",
        category: Optional[str] = None,
        min_price: float = 0,
        max_price: float = 99999,
        in_stock: bool = True,
        top_n: int = 5,
    ) -> pd.DataFrame:
        """Full-text + filter search over product catalog."""
        df = self.products.copy()

        # Stock filter
        if in_stock:
            df = df[df["stock"] > 0]

        # Status filter
        df = df[df["status"] == "active"]

        # Price range
        df["effective_price"] = df["price"] * (1 - df["discount_pct"] / 100)
        df = df[(df["effective_price"] >= min_price) & (df["effective_price"] <= max_price)]

        # Category filter
        if category:
            df = df[df["category"].str.lower() == category.lower()]

        # Keyword match (name + description + category)
        if query:
            q = query.lower()
            mask = (
                df["name"].str.lower().str.contains(q, na=False)
                | df["description"].str.lower().str.contains(q, na=False)
                | df["category"].str.lower().str.contains(q, na=False)
                | df["brand"].str.lower().str.contains(q, na=False)
            )
            df = df[mask]

        # Sort by rating * log(review_count)
        df["score"] = df["rating"] * np.log1p(df["review_count"])
        df = df.sort_values("score", ascending=False).head(top_n)
        return df[["product_id", "name", "category", "brand", "price", "discount_pct",
                   "effective_price", "stock", "rating", "review_count", "description"]]

    def get_product_by_id(self, product_id: str) -> Optional[dict]:
        """Retrieve a single product by ID."""
        row = self.products[self.products["product_id"] == product_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def compare_products(self, product_ids: list[str]) -> pd.DataFrame:
        """Return side-by-side comparison of given products."""
        df = self.products[self.products["product_id"].isin(product_ids)].copy()
        df["effective_price"] = df["price"] * (1 - df["discount_pct"] / 100)
        cols = ["product_id", "name", "category", "brand", "price", "discount_pct",
                "effective_price", "stock", "rating", "review_count"]
        return df[cols]

    # ── Affinity / Recommendations ──────────────────────────────────────────

    def get_recommendations(self, product_id: str, top_n: int = 5) -> pd.DataFrame:
        """Return top-N recommended products based on affinity scores."""
        aff = self.affinity
        mask = (aff["product_id_a"] == product_id) | (aff["product_id_b"] == product_id)
        related = aff[mask].copy()

        # Normalise — always get the "other" product
        related["other_id"] = np.where(
            related["product_id_a"] == product_id,
            related["product_id_b"],
            related["product_id_a"],
        )
        related = related.sort_values("affinity_score", ascending=False).head(top_n)

        result = related.merge(
            self.products[["product_id", "name", "category", "price", "rating", "stock"]],
            left_on="other_id",
            right_on="product_id",
            how="left",
        )
        result = result[result["stock"] > 0]
        return result[["other_id", "name", "category", "price", "rating", "affinity_score"]].rename(
            columns={"other_id": "product_id"}
        )

    # ── Customer Queries ─────────────────────────────────────────────────────

    def get_customer(self, customer_id: str) -> Optional[dict]:
        row = self.customers[self.customers["customer_id"] == customer_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def validate_customer(self, customer_id: str) -> bool:
        return not self.customers[self.customers["customer_id"] == customer_id].empty

    def get_customer_history(self, customer_id: str, top_n: int = 5) -> pd.DataFrame:
        """Return recent orders for a customer with product details."""
        orders = self.orders[self.orders["customer_id"] == customer_id].sort_values(
            "order_date", ascending=False
        ).head(top_n)

        items = self.order_items[self.order_items["order_id"].isin(orders["order_id"])]
        items = items.merge(
            self.products[["product_id", "name", "category"]],
            on="product_id", how="left"
        )
        return items[["order_id", "product_id", "name", "category", "quantity", "unit_price", "line_total"]]

    def get_customer_preferences(self, customer_id: str) -> dict:
        """Derive preferred categories & brands from interaction history."""
        inter = self.interactions[self.interactions["customer_id"] == customer_id]
        if inter.empty:
            return {"preferred_categories": [], "preferred_brands": []}

        enriched = inter.merge(
            self.products[["product_id", "category", "brand"]],
            on="product_id", how="left"
        )
        top_cats = (
            enriched.groupby("category").size().sort_values(ascending=False).head(3).index.tolist()
        )
        top_brands = (
            enriched.groupby("brand").size().sort_values(ascending=False).head(3).index.tolist()
        )
        return {"preferred_categories": top_cats, "preferred_brands": top_brands}

    # ── Order / Cart Management ──────────────────────────────────────────────

    def check_stock(self, product_id: str, quantity: int = 1) -> dict:
        """Check if requested quantity is available."""
        product = self.get_product_by_id(product_id)
        if not product:
            return {"available": False, "reason": "Product not found"}
        if product["status"] == "discontinued":
            return {"available": False, "reason": "Product discontinued"}
        if product["stock"] < quantity:
            return {
                "available": False,
                "reason": f"Only {product['stock']} units in stock (requested {quantity})",
            }
        return {"available": True, "stock": product["stock"]}

    def create_order(
        self,
        customer_id: str,
        cart: list[dict],  # [{"product_id": ..., "quantity": ...}, ...]
        payment_method: str = "credit_card",
    ) -> dict:
        """Simulate order creation; validates stock + customer."""
        if not self.validate_customer(customer_id):
            return {"success": False, "error": f"Unknown customer {customer_id}"}

        line_items = []
        total = 0.0
        for item in cart:
            stock_check = self.check_stock(item["product_id"], item["quantity"])
            if not stock_check["available"]:
                return {"success": False, "error": f"Stock issue for {item['product_id']}: {stock_check['reason']}"}

            product = self.get_product_by_id(item["product_id"])
            unit_price = product["price"] * (1 - product["discount_pct"] / 100)
            line_total = round(unit_price * item["quantity"], 2)
            total += line_total
            line_items.append({
                "product_id": item["product_id"],
                "name": product["name"],
                "quantity": item["quantity"],
                "unit_price": round(unit_price, 2),
                "line_total": line_total,
            })

            # Simulate stock deduction (in-memory only)
            idx = self.products[self.products["product_id"] == item["product_id"]].index[0]
            self.products.at[idx, "stock"] -= item["quantity"]

        import random, string
        order_id = "O" + "".join(random.choices(string.digits, k=5))
        return {
            "success": True,
            "order_id": order_id,
            "customer_id": customer_id,
            "items": line_items,
            "total": round(total, 2),
            "payment_method": payment_method,
            "status": "confirmed",
        }

    # ── Session Context ──────────────────────────────────────────────────────

    def get_session_context(self, customer_id: str) -> dict:
        """Return recent session summary for context initialisation."""
        sessions = self.sessions[self.sessions["customer_id"] == customer_id].sort_values(
            "session_date", ascending=False
        ).head(3)

        if sessions.empty:
            return {}

        latest = sessions.iloc[0]
        return {
            "last_session_date": str(latest.get("session_date", "")),
            "avg_duration_min": round(sessions["duration_minutes"].mean(), 1),
            "common_categories": latest.get("categories_browsed", ""),
            "exit_intent": latest.get("exit_intent", ""),
            "cart_adds_last_session": int(latest.get("cart_adds", 0)),
        }
