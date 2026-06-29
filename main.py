"""
GenAI Agentic Shopping Assistant — CLI Entry Point
Usage:
    python main.py                    # Interactive chat (requires ANTHROPIC_API_KEY)
    python main.py --demo             # Run a scripted demo conversation
    python main.py --eval             # Run the offline evaluation suite
    python main.py --rag              # Run the RAG demo
    python main.py --customer C0001   # Start with a specific customer loaded
"""

import argparse
import os
import sys

def run_eval():
    from src.evaluate import OfflineEvaluator, print_report
    print("Running offline evaluation suite...\n")
    ev = OfflineEvaluator()
    results = ev.run_all()
    print_report(results)


def run_rag():
    from src.rag import ProductRAG
    rag = ProductRAG()
    queries = [
        "wireless audio device for working out",
        "something to make healthy meals at home",
        "beginner programming book",
    ]
    for q in queries:
        print(f"\n🔍 Query: '{q}'")
        for r in rag.semantic_search(q, top_k=3):
            print(f"  [{r['similarity']:.3f}] {r['name']} ({r['category']}) — ${r['price']}")


def run_demo(customer_id=None):
    """Scripted demo that exercises the agent without LLM (tool layer only)."""
    from src.data_store import DataStore
    from src.tools import ToolExecutor

    print("\n" + "═" * 60)
    print("  DEMO: Tool Layer Walkthrough (no LLM API key needed)")
    print("═" * 60)

    ds = DataStore()
    ex = ToolExecutor(ds)

    steps = [
        ("search_products", {"query": "wireless headphones", "max_price": 150, "top_n": 3}),
        ("get_customer_profile", {"customer_id": customer_id or "C0001"}),
        ("check_stock", {"product_id": "P0001", "quantity": 2}),
        ("add_to_cart", {"product_id": "P0001", "quantity": 1}),
        ("get_recommendations", {"product_id": "P0001", "top_n": 3}),
        ("view_cart", {}),
        ("place_order", {"customer_id": customer_id or "C0001", "payment_method": "credit_card"}),
    ]

    import json
    for tool, inp in steps:
        print(f"\n▶ {tool}({', '.join(f'{k}={v}' for k,v in inp.items())})")
        result = ex.execute(tool, inp)
        preview = json.dumps(result, default=str, indent=2)
        lines = preview.split("\n")
        if len(lines) > 20:
            preview = "\n".join(lines[:20]) + "\n  ... (truncated)"
        print(preview)


def run_chat(customer_id=None):
    """Interactive chat loop using the full LLM agent."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("⚠  ANTHROPIC_API_KEY not set.")
        print("   Set it with: export ANTHROPIC_API_KEY=sk-ant-...")
        print("   Or run --demo for the offline tool-layer demo.\n")
        run_demo(customer_id)
        return

    from src.agent import ShoppingAgent
    agent = ShoppingAgent(api_key=api_key, verbose=False)

    if customer_id:
        agent.set_customer(customer_id)
        profile = agent.executor.execute("get_customer_profile", {"customer_id": customer_id})
        name = profile.get("customer", {}).get("name", customer_id)
        print(f"\n✓ Loaded customer: {name} ({customer_id})")

    print("\n" + "═" * 60)
    print("  ShopBot — GenAI Agentic Shopping Assistant")
    print("  Type 'quit' or 'exit' to end  |  'reset' to start over")
    print("═" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye! Happy shopping! 🛒")
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("[Session reset]\n")
            continue

        print("\nShopBot: ", end="", flush=True)
        response = agent.chat(user_input)
        print(response)
        print()


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GenAI Agentic Shopping Assistant")
    parser.add_argument("--demo",     action="store_true", help="Run scripted tool-layer demo")
    parser.add_argument("--eval",     action="store_true", help="Run evaluation suite")
    parser.add_argument("--rag",      action="store_true", help="Run RAG demo")
    parser.add_argument("--customer", type=str, default=None, help="Customer ID to preload")
    args = parser.parse_args()

    # Add project root to path
    sys.path.insert(0, os.path.dirname(__file__))

    if args.eval:
        run_eval()
    elif args.rag:
        run_rag()
    elif args.demo:
        run_demo(args.customer)
    else:
        run_chat(args.customer)
