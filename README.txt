GenAI Agentic Shopping & Product Discovery Assistant
====================================================

Category: Agentic AI / GenAI

Data Files: browsing_session_summaries.csv, customer_interactions.csv, customers.csv, order_items.csv, orders.csv, product_affinity_scores.csv, products.csv


PROBLEM STATEMENT
-----------------

Conversational shopping assistants that only answer questions leave value on the table. Customers want agents that can search inventory, compare options, add items to a cart, and progress toward purchase through autonomous multi-step actions.
Agentic shopping combines GenAI reasoning with tool use: product search, affinity lookup, order creation, and session state management. The agent must maintain context across turns and execute actions safely with confirmation for irreversible steps.
Datasets include full retail catalog and behavioral tables—products, customers, interactions, orders, order items, browsing sessions, and affinity scores. Students build a tool-using agent that personalizes discovery and demonstrates completed purchase flows on synthetic data.


OBJECTIVES
----------

1. Select a foundation model (GPT-4 / Azure OpenAI) and build a RAG vector store over products.csv enriched with product_reviews.csv and product_affinity_scores.csv for semantic product discovery with citation grounding.
2. Design a LangGraph state machine with agent nodes for product search, affinity lookup, and session context initialized from browsing_session_summaries.csv and customer_interactions.csv preferences.
3. Implement LangGraph tool nodes wrapping queries on products.csv, product_affinity_scores.csv, and orders.csv with multi-step workflow orchestration: discover → compare → add to cart → confirm using order_items.csv schema.
4. Configure human-in-the-loop confirmation nodes for irreversible purchase actions; validate tool outputs against business rules (stock from products.csv, customer_id from customers.csv).
5. Evaluate task completion rate on 20 scripted shopping scenarios with ground-truth order_ids; measure end-to-end agent trace observability and failure recovery (out-of-stock, ambiguous queries, user corrections).
6. Deploy the full GenAI + Agentic shopping pipeline from user trigger through LangGraph orchestration, RAG-grounded recommendations, and autonomous purchase actions with documented prompts, state graph, and tracing.


NOTES
-----

Technology Reference
~~~~~~~~~~~~~~~~~~
  - GPT-4 / Azure OpenAI for generation and product-catalog embeddings RAG layer; LangGraph state machine with shopping workflow nodes, tool bindings, conditional edges, and human-in-the-loop purchase confirmation; end-to-end pipeline from discovery trigger through multi-step agent actions with observability/tracing.

Dataset Descriptions
~~~~~~~~~~~~~~~~~~~~
  - browsing_session_summaries.csv: Aggregated session features: duration, pages viewed, categories browsed, and exit intent signals.
  - customer_interactions.csv: Behavioral event stream: views, clicks, cart adds, purchases, and wishlists with timestamps.
  - customers.csv: Customer master records with demographics, signup dates, contact attributes, and account metadata.
  - order_items.csv: Line-item detail for each order: product_id, quantity, unit price, and discounts.
  - orders.csv: Order header transactions linking customers to purchase dates, amounts, and fulfillment status.
  - product_affinity_scores.csv: Precomputed product-to-product affinity or co-purchase scores for recommendation graphs.
  - products.csv: Product catalog with categories, pricing, stock levels, image URLs, and lifecycle status.

How Datasets Relate and Join
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- Join customers.csv to orders.csv on customer_id for purchase history features.
- Join orders.csv to order_items.csv on order_id for line-item detail.

Suggested ML / Analytics Approach
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Design a tool-using agent with explicit planning: parse user intent, select tools (SQL/CSV queries, policy retrieval, record updates), execute steps, and verify outputs against schema. Ground all policy and medical content in JSON/CSV sources. Log traces for audit.

Evaluation Metrics
~~~~~~~~~~~~~~~~~~
Task completion rate, grounded answer rate, citation accuracy, escalation rate, and SLA compliance.

Student Deliverables
~~~~~~~~~~~~~~~~~~~~
- Data exploration notebook or report documenting schema, missing values, and join diagrams for all project files.
- Implemented pipeline (Python preferred) reproducible from raw CSV/JSON/JSONL/DB files in this folder.
- Model, agent, or analytics outputs with held-out evaluation using the metrics above.
- Written summary (2-3 pages) interpreting results, limitations, and recommended production next steps.
- Artifact export appropriate to project type: scored CSV, recommendation lists, agent trace logs, dashboard screenshots, or generated report samples.

Technical Notes
~~~~~~~~~~~~~~~
- All data is synthetic and intended for education, portfolio demonstrations, and prototyping.
- Do not assume external APIs or live systems; simulate tool calls against local files.
- When using GenAI components, document prompts, retrieval configuration, and safety guardrails explicitly.
- Preserve reproducibility: set random seeds, document train/validation splits, and version any embedding models used.
