"""
GenAI Agentic Shopping Assistant
─────────────────────────────────
Multi-turn agent using Anthropic tool-use with a LangGraph-inspired state machine.

States:  IDLE → DISCOVER → COMPARE → CART → CONFIRM → PURCHASE → DONE
Nodes:   ProductSearch, AffinityLookup, CartManager, HumanConfirmation, OrderExecution
"""

import os
import json
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
import anthropic

from src.data_store import DataStore
from src.tools import TOOL_SCHEMAS, ToolExecutor

# ─── State Machine ────────────────────────────────────────────────────────────

class AgentState(str, Enum):
    IDLE     = "idle"
    DISCOVER = "discover"
    COMPARE  = "compare"
    CART     = "cart"
    CONFIRM  = "confirm"    # Human-in-the-loop gate before purchase
    PURCHASE = "purchase"   # Irreversible — post confirmation
    DONE     = "done"


@dataclass
class ShoppingSession:
    """Mutable session state persisted across turns."""
    customer_id:   Optional[str]  = None
    state:         AgentState     = AgentState.IDLE
    conversation:  list           = field(default_factory=list)  # Anthropic message history
    pending_order: Optional[dict] = None   # Staged order awaiting confirmation
    turn_count:    int            = 0


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are ShopBot, an intelligent agentic shopping assistant for an online retail store.

Your job is to help customers discover products, compare options, manage their cart, and complete purchases.

## Workflow
Follow this multi-step flow:
1. DISCOVER — Understand what the customer wants, search the catalog, and suggest relevant products.
2. COMPARE  — If asked, compare products side-by-side to help the customer decide.
3. CART     — Add chosen items to the cart. Always confirm what was added.
4. CONFIRM  — Before placing any order, summarise the cart and EXPLICITLY ask the customer to confirm.
5. PURCHASE — Only place the order after receiving clear confirmation (yes/confirm/proceed).

## Rules
- NEVER place an order without explicit customer confirmation.
- Always check stock before recommending add-to-cart.
- Personalise suggestions using the customer's profile if available.
- Be concise but friendly. Use bullet points for product lists.
- If a query is ambiguous, ask one clarifying question.
- For out-of-stock items, proactively suggest alternatives.
- Cite product IDs when referring to specific items (e.g. "Wireless Headphones [P0001]").

## Available Tools
You have tools for: searching products, comparing products, getting recommendations,
loading customer profiles, checking stock, managing cart, and placing orders.
"""


# ─── Agent ────────────────────────────────────────────────────────────────────

class ShoppingAgent:
    """Agentic shopping assistant with tool-use and state management."""

    # Irreversible tools that require human-in-the-loop confirmation
    IRREVERSIBLE_TOOLS = {"place_order"}

    def __init__(self, api_key: Optional[str] = None, verbose: bool = True):
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        self.ds       = DataStore()
        self.executor = ToolExecutor(self.ds)
        self.session  = ShoppingSession()
        self.verbose  = verbose
        self.model    = "claude-sonnet-4-6"

    # ── Public Interface ──────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """Process one user turn; returns assistant's text response."""
        self.session.turn_count += 1
        self._update_state(user_message)

        self.session.conversation.append({"role": "user", "content": user_message})

        response_text = self._agentic_loop()

        self.session.conversation.append({"role": "assistant", "content": response_text})
        return response_text

    def set_customer(self, customer_id: str):
        """Inject customer context at session start."""
        self.session.customer_id = customer_id

    def reset(self):
        """Start a fresh session."""
        self.session  = ShoppingSession()
        self.executor = ToolExecutor(self.ds)

    # ── State Transitions ─────────────────────────────────────────────────────

    def _update_state(self, message: str):
        """Heuristic state transitions based on user intent keywords."""
        m = message.lower()
        if any(w in m for w in ["search", "find", "looking for", "show me", "recommend", "suggest"]):
            self.session.state = AgentState.DISCOVER
        elif any(w in m for w in ["compare", "difference", "vs", "which is better"]):
            self.session.state = AgentState.COMPARE
        elif any(w in m for w in ["add to cart", "buy", "purchase", "order", "checkout"]):
            self.session.state = AgentState.CART
        elif any(w in m for w in ["yes", "confirm", "proceed", "go ahead", "place order"]):
            if self.session.state == AgentState.CONFIRM:
                self.session.state = AgentState.PURCHASE
        elif any(w in m for w in ["no", "cancel", "stop", "don't"]):
            if self.session.state == AgentState.CONFIRM:
                self.session.state = AgentState.CART

    # ── Agentic Loop ──────────────────────────────────────────────────────────

    def _agentic_loop(self, max_iterations: int = 10) -> str:
        """
        Core agentic loop:
        1. Call model
        2. If model wants to use a tool, execute it (with HitL guard for irreversible tools)
        3. Feed result back; repeat until model returns final text
        """
        messages = list(self.session.conversation)
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            if self.verbose:
                print(f"  [Agent loop iteration {iteration}]")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )

            if self.verbose:
                print(f"  stop_reason: {response.stop_reason}")

            # ── Final text response ──────────────────────────────────────────
            if response.stop_reason == "end_turn":
                text_parts = [b.text for b in response.content if hasattr(b, "text")]
                return "\n".join(text_parts)

            # ── Tool use ─────────────────────────────────────────────────────
            if response.stop_reason == "tool_use":
                tool_blocks   = [b for b in response.content if b.type == "tool_use"]
                tool_results  = []

                for block in tool_blocks:
                    tool_name  = block.name
                    tool_input = block.input

                    if self.verbose:
                        print(f"  Tool call: {tool_name}({json.dumps(tool_input, default=str)[:120]})")

                    # ── Human-in-the-loop guard ──────────────────────────────
                    if tool_name in self.IRREVERSIBLE_TOOLS:
                        if self.session.state != AgentState.PURCHASE:
                            # Not yet confirmed — block and ask
                            tool_result = {
                                "blocked": True,
                                "reason": (
                                    "Order placement requires explicit customer confirmation. "
                                    "Please summarise the cart and ask the customer to confirm "
                                    "before calling place_order again."
                                ),
                            }
                            self.session.state = AgentState.CONFIRM
                        else:
                            tool_result = self.executor.execute(tool_name, tool_input)
                            self.session.state = AgentState.DONE
                    else:
                        tool_result = self.executor.execute(tool_name, tool_input)

                    if self.verbose:
                        result_preview = json.dumps(tool_result, default=str)[:200]
                        print(f"  Tool result: {result_preview}")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(tool_result, default=str),
                    })

                # Append assistant turn + tool results and continue
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})
                continue

            # Unexpected stop reason
            break

        return "I'm sorry, I ran into an issue processing your request. Please try again."
