# Architecture (One Page)

This project, **Human Knowledge Preserver**, is a *tool-augmented survival knowledge assistant* built to keep answers practical and grounded. The guiding design choice is: **use the LLM for planning and synthesis, but rely on tools + retrieval for “facts” and step-by-step guidance**.

### High-level layers

- **UI layer (`app.py`)**: Streamlit chat UI, session state, and response synthesis.
- **Orchestration layer (`orchestrator.py`)**: NVIDIA-style “Brain / Body / Guardrail” loop that plans tool calls, executes them (with parallelism), validates outputs, and retries when needed.
- **Tools layer (`tools.py`)**: A registry of callable capabilities (RAG over WikiHow, Wikipedia lookup, weather, location/geocoding, daylight, astronomy, edible plants, planning/prioritization, resource calculations, skill tracking, offline guide creation).
- **Retrieval layer (`build_vector_store.py`, `vector_db/`, and `tools.py`)**: A local Chroma vector store built from a WikiHow dataset and queried with adaptive retrieval strategies.

### End-to-end request flow (what happens on each chat turn)

1. **User prompt enters Streamlit** (`app.py`).
2. **LLM is loaded once** via `load_llm()` (Ollama `llama3`) and cached. Immediately after load, `set_llm_for_hyde(llm)` wires that same model into retrieval enhancements (HyDE/multi-query/reranking) so retrieval and synthesis share a consistent model.
3. **Orchestration pipeline runs** (`OrchestrationPipeline.run()` in `orchestrator.py`) in three explicit phases:
   - **Orchestrator (Brain)**: reads the tool catalog (`TOOL_SCHEMAS` from `tools.py`), analyzes the query (including multi-turn context via `ConversationMemory`), and returns a strict JSON plan containing tool calls + parameters + priorities.
   - **Worker (Body)**: executes the planned tools. Tools with the same priority are executed in parallel via a thread pool.
   - **Guardrail (Quality Control)**: validates each tool output using schema-driven checks (min length, required markers, “must not contain” filters like video-game terms, and optional LLM-based relevance checks). If validation fails, it produces a retry queue with adjusted parameters and re-executes (bounded by `max_retries`).
4. **Adaptive RAG strategy is applied before retrieval tools execute**: the Orchestrator computes a query complexity score and attaches `recommended_retrieval_strategy` (`standard`, `hyde_only`, `multi_query_with_reranking`). `app.py` then calls `configure_rag_strategy(...)`, which flips `RAG_CONFIG` flags in `tools.py`. This is the key coupling that makes RAG “smart” without hardcoding behavior into the UI.
5. **Synthesis**: `synthesize_response(...)` in `app.py` prompts the LLM using the *validated* tool outputs (not raw tool output) and produces the final user-facing answer with safety warnings and light citations (e.g., “According to WikiHow…”).
6. **Conversation memory update**: user prompts are stored into `ConversationMemory` during `pipeline.run()`, and assistant responses are appended after synthesis (`pipeline.add_response_to_memory(...)`). This enables follow-up queries like “what about Cork?” to reuse prior intent patterns without leaking “meta” commentary into the final answer.
7. **Daily logging**: `log_orchestration_event(...)` appends concise entries to `logs/YYYY-MM-DD.md` so tool usage, retries, and latency are auditable without filling a single giant log file.

### Why tools (and what “tool schemas” buy us)

Survival questions are often multi-intent (“weather + daylight + water purification”), and many parts should be **deterministic** (current weather, sunrise time) or **grounded** (procedural steps). The tool layer does two things:

- **Grounding**: tools fetch or retrieve information instead of having the LLM invent it.
- **Composability**: the orchestrator can combine multiple independent evidence sources into one answer.

`TOOL_SCHEMAS` in `tools.py` is the contract between the Orchestrator and the tools. Each tool declares:

- **description + use_when**: how the “Brain” should route intents.
- **required params**: enabling plan validation and automatic parameter repair.
- **validation rules**: enabling guardrails to reject low-quality tool outputs and trigger retries.

### RAG system (WikiHow) and what HyDE changed

The WikiHow corpus is stored locally in **Chroma** (`vector_db/`) with **HuggingFace embeddings** (`sentence-transformers/all-MiniLM-L6-v2`). The base RAG flow is similarity search, but we added an adaptive pipeline to close the semantic gap between *questions* and *instructional text*.

In `tools.py`, `search_wikihow()` implements a strategy-aware pipeline:

- **Standard retrieval**: embed query → vector search → top docs.
- **HyDE retrieval (`HydeRetriever`)**: generate multiple hypothetical WikiHow-style answers for the question (using the LLM), embed those hypothetical documents, **average embeddings**, and search using that averaged vector. This aligns the query representation with the writing style of the stored documents.
- **Multi-query + reranking**: rewrite the query into multiple variants (`MultiQueryExpander`), retrieve across variants, deduplicate, then **rerank** with the LLM by scoring each candidate for relevance (0–10) and selecting the best few.

The orchestrator picks a strategy based on query complexity:

- **Low complexity → `standard`**: fastest path.
- **Medium complexity → `hyde_only`**: better semantic match for “how-to” questions without the full cost of reranking.
- **High complexity → `multi_query_with_reranking`**: most expensive, best recall + precision for multi-intent or comparative prompts.

### NVIDIA-style orchestration: thought process and design intent

We adopted an NVIDIA-inspired split between planning, execution, and validation because it makes failures debuggable and keeps quality control systematic:

- **Planning is explicit and inspectable**: the Orchestrator returns JSON (tools + params + priorities), so we can display it in debug mode and log it for auditing.
- **Execution is mechanical**: the Worker is intentionally “dumb”—it just runs tools and captures timing + errors.
- **Validation is centralized**: the Guardrail enforces tool-specific quality checks and can request retries *before* synthesis, preventing bad tool output from polluting the final answer.

The file `NVIDIA_TOOL_Orchestrator` is a pointer to an external inspiration/reference ([video link](https://youtube.com/watch?v=0yfyrwP6uOA&start=2)), but the implemented code is in `orchestrator.py`.

### Key design trade-offs

- **Local-first**: Ollama + local Chroma makes the core loop reproducible and demo-friendly without paid APIs.
- **LLM where it’s strongest**: planning, query rewriting (HyDE/multi-query), and synthesis; not long-term factual storage.
- **Fail-safe defaults**: if HyDE/multi-query/reranking can’t run (e.g., no LLM set), `search_wikihow()` falls back to standard retrieval; if planning fails, the Orchestrator emits a conservative fallback plan.
- **Observability**: daily markdown logs and a debug UI give a clear story during evaluation and demos: “what tools ran, why, and did validation retry?”


