"""
Agent Tools — Anthropic tool-use schemas + Python implementations.
Each tool wraps a DataStore query and returns a JSON-serialisable dict.
"""

import json
from typing import Any
from src.data_store import DataStore

# ─── Tool Schemas (Anthropic tool-use format) ────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "search_products",
        "description": (
            "Search the product catalog by keyword, category, and price range. "
            "Returns matching products with name, price, rating, and stock info. "
            "Use this to discover products based on what the customer wants."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword search query (e.g. 'wireless headphones', 'running shoes')"
                },
                "category": {
                    "type": "string",
                    "description": "Product category filter. One of: Electronics, Clothing, Home & Kitchen, Books, Sports, Beauty, Toys"
                },
                "min_price": {"type": "number", "description": "Minimum price in USD"},
                "max_price": {"type": "number", "description": "Maximum price in USD"},
                "in_stock":  {"type": "boolean", "description": "Only show in-stock items (default true)"},
                "top_n":     {"type": "integer",  "description": "Number of results to return (default 5)"},
            },
            "required": [],
        },
    },
    {
        "name": "compare_products",
        "description": (
            "Compare multiple products side-by-side on price, rating, stock, and discount. "
            "Use this when the customer wants to decide between specific products."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "product_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of product IDs to compare (2–5 products)"
                }
            },
            "required": ["product_ids"],
        },
    },
    {
        "name": "get_recommendations",
        "description": (
            "Get personalised product recommendations similar to a given product, "
            "using co-purchase affinity scores. Use after the customer shows interest in a product."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {
                    "type": "string",
                    "description": "The product ID to find recommendations for"
                },
                "top_n": {"type": "integer", "description": "Number of recommendations (default 5)"},
            },
            "required": ["product_id"],
        },
    },
    {
        "name": "get_customer_profile",
        "description": (
            "Retrieve customer profile, preferences, and recent purchase history. "
            "Use at the start of a session to personalise recommendations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "The customer ID (e.g. C0001)"
                }
            },
            "required": ["customer_id"],
        },
    },
    {
        "name": "check_stock",
        "description": (
            "Check whether a specific product is available in the requested quantity. "
            "Always call this before adding to cart or placing an order."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string", "description": "The product ID"},
                "quantity":   {"type": "integer", "description": "Requested quantity"},
            },
            "required": ["product_id"],
        },
    },
    {
        "name": "add_to_cart",
        "description": (
            "Add a product to the customer's shopping cart. "
            "This is a reversible action — no payment is charged yet. "
            "Returns the updated cart contents."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string", "description": "Product ID to add"},
                "quantity":   {"type": "integer", "description": "Quantity to add (default 1)"},
            },
            "required": ["product_id"],
        },
    },
    {
        "name": "view_cart",
        "description": "View the current contents of the shopping cart with item totals.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "remove_from_cart",
        "description": "Remove a product from the cart (reversible action).",
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string", "description": "Product ID to remove"},
            },
            "required": ["product_id"],
        },
    },
    {
        "name": "place_order",
        "description": (
            "IRREVERSIBLE: Place the order and process payment for items in the cart. "
            "Only call this AFTER the customer explicitly confirms they want to purchase. "
            "Requires customer_id and payment_method."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id":     {"type": "string", "description": "Customer ID placing the order"},
                "payment_method":  {
                    "type": "string",
                    "description": "Payment method: credit_card, debit_card, paypal, upi"
                },
            },
            "required": ["customer_id", "payment_method"],
        },
    },
    {
        "name": "get_order_status",
        "description": "Look up the status and details of a previous order.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID (e.g. O00123)"},
            },
            "required": ["order_id"],
        },
    },
]


# ─── Tool Executor ────────────────────────────────────────────────────────────

class ToolExecutor:
    """Executes tool calls against the DataStore and in-memory cart."""

    def __init__(self, data_store: DataStore):
        self.ds = data_store
        self.cart: list[dict] = []   # [{"product_id": ..., "quantity": ..., "name": ..., "unit_price": ...}]

    def execute(self, tool_name: str, tool_input: dict) -> Any:
        """Route tool call to the correct handler."""
        handlers = {
            "search_products":    self._search_products,
            "compare_products":   self._compare_products,
            "get_recommendations": self._get_recommendations,
            "get_customer_profile": self._get_customer_profile,
            "check_stock":        self._check_stock,
            "add_to_cart":        self._add_to_cart,
            "view_cart":          self._view_cart,
            "remove_from_cart":   self._remove_from_cart,
            "place_order":        self._place_order,
            "get_order_status":   self._get_order_status,
        }
        handler = handlers.get(tool_name)
        if not handler:
            return {"error": f"Unknown tool: {tool_name}"}
        try:
            return handler(**tool_input)
        except Exception as e:
            return {"error": str(e)}

    # ── Handlers ─────────────────────────────────────────────────────────────

    def _search_products(self, query="", category=None, min_price=0,
                         max_price=99999, in_stock=True, top_n=5):
        df = self.ds.search_products(query, category, min_price, max_price, in_stock, top_n)
        if df.empty:
            return {"results": [], "message": "No products found matching your criteria."}
        records = df.to_dict(orient="records")
        for r in records:
            r["effective_price"] = round(r["effective_price"], 2)
        return {"results": records, "count": len(records)}

    def _compare_products(self, product_ids: list):
        df = self.ds.compare_products(product_ids)
        if df.empty:
            return {"error": "No products found with given IDs"}
        return {"comparison": df.to_dict(orient="records")}

    def _get_recommendations(self, product_id: str, top_n: int = 5):
        df = self.ds.get_recommendations(product_id, top_n)
        if df.empty:
            return {"recommendations": [], "message": "No recommendations available."}
        return {"source_product": product_id, "recommendations": df.to_dict(orient="records")}

    def _get_customer_profile(self, customer_id: str):
        customer = self.ds.get_customer(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}
        prefs  = self.ds.get_customer_preferences(customer_id)
        history = self.ds.get_customer_history(customer_id, top_n=5)
        session = self.ds.get_session_context(customer_id)
        return {
            "customer": {k: str(v) for k, v in customer.items()},
            "preferences": prefs,
            "recent_purchases": history.to_dict(orient="records"),
            "session_context": session,
        }

    def _check_stock(self, product_id: str, quantity: int = 1):
        return self.ds.check_stock(product_id, quantity)

    def _add_to_cart(self, product_id: str, quantity: int = 1):
        stock = self.ds.check_stock(product_id, quantity)
        if not stock["available"]:
            return {"success": False, "error": stock["reason"]}

        product = self.ds.get_product_by_id(product_id)
        unit_price = round(product["price"] * (1 - product["discount_pct"] / 100), 2)

        # Update quantity if already in cart
        for item in self.cart:
            if item["product_id"] == product_id:
                item["quantity"] += quantity
                item["subtotal"] = round(item["unit_price"] * item["quantity"], 2)
                return {"success": True, "cart": self.cart, "message": f"Updated quantity for {product['name']}"}

        self.cart.append({
            "product_id": product_id,
            "name": product["name"],
            "quantity": quantity,
            "unit_price": unit_price,
            "subtotal": round(unit_price * quantity, 2),
        })
        return {
            "success": True,
            "message": f"Added {product['name']} to cart",
            "cart_item_count": len(self.cart),
            "cart": self.cart,
        }

    def _view_cart(self):
        if not self.cart:
            return {"cart": [], "total": 0.0, "message": "Your cart is empty."}
        total = round(sum(item["subtotal"] for item in self.cart), 2)
        return {"cart": self.cart, "total": total, "item_count": len(self.cart)}

    def _remove_from_cart(self, product_id: str):
        before = len(self.cart)
        self.cart = [i for i in self.cart if i["product_id"] != product_id]
        if len(self.cart) == before:
            return {"success": False, "error": f"{product_id} not found in cart"}
        return {"success": True, "cart": self.cart}

    def _place_order(self, customer_id: str, payment_method: str = "credit_card"):
        if not self.cart:
            return {"success": False, "error": "Cart is empty. Add items before placing an order."}

        cart_items = [{"product_id": i["product_id"], "quantity": i["quantity"]} for i in self.cart]
        result = self.ds.create_order(customer_id, cart_items, payment_method)

        if result["success"]:
            self.cart = []  # clear cart on success
        return result

    def _get_order_status(self, order_id: str):
        orders = self.ds.orders
        row = orders[orders["order_id"] == order_id]
        if row.empty:
            return {"found": False, "message": f"Order {order_id} not found"}
        order = row.iloc[0].to_dict()

        items = self.ds.order_items[self.ds.order_items["order_id"] == order_id]
        items = items.merge(self.ds.products[["product_id", "name"]], on="product_id", how="left")
        order["items"] = items[["product_id", "name", "quantity", "unit_price", "line_total"]].to_dict(orient="records")
        return {k: str(v) if not isinstance(v, (list, dict)) else v for k, v in order.items()}
