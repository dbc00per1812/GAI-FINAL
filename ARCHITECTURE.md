# System Architecture (Human Knowledge Preserver)

This project is a **tool-augmented survival knowledge assistant**. The core design goal is: **answers should be practical and grounded in retrieved/validated sources**, with the LLM primarily used for (1) planning, (2) light reasoning, and (3) synthesis.

## High-level components

At runtime the system splits into four layers:

- **UI layer (`app.py`)**: Streamlit chat interface and session state.
- **Orchestration layer (`orchestrator.py`)**: NVIDIA-style “Brain / Body / Guardrail” pipeline that plans tool usage, executes tools, validates results, and retries on failure.
- **Tools layer (`tools.py`)**: A registry of callable tools (WikiHow RAG, Wikipedia lookup, weather/geocoding, daylight/astronomy, edible plants, prioritization, resource calculation, skill tracking, offline guides).
- **Retrieval layer (`tools.py`, `build_vector_store.py`, `vector_db/`)**: Chroma vector store built from local documents, queried with adaptive retrieval strategies (standard / HyDE / multi-query + reranking).

## End-to-end request flow (what happens on each user prompt)

1. **User prompt enters Streamlit** (`app.py`).
2. **LLM is loaded once** via `load_llm()` (Ollama `llama3`), then stored in Streamlit cache. `set_llm_for_hyde(llm)` wires that same model into the RAG retrieval enhancements.
3. **Pipeline run**: `OrchestrationPipeline.run(prompt)` executes three explicit phases:
   - **Orchestrator (“Brain”)**: reads the tool catalog (`TOOL_SCHEMAS` from `tools.py`), checks conversation context, estimates query complexity, then returns a JSON plan describing which tools to call and with what parameters.
   - **Worker (“Body”)**: executes tool calls (parallelizing same-priority calls) and records execution metadata (params, timing, success/errors).
   - **Guardrail (“Quality Control”)**: validates each tool result (min length, markers, “must not contain” filters, and optional LLM-based relevance checks). If validation fails, it generates a **retry queue** with adjusted parameters and re-runs (bounded by `max_retries`).
4. **Dynamic RAG strategy selection**: the plan includes `recommended_retrieval_strategy` derived from complexity scoring (low → standard, medium → HyDE, high → multi-query + rerank). `app.py` applies this via `configure_rag_strategy(...)` before retrieval tools run.
5. **Synthesis**: `synthesize_response(...)` prompts the LLM with the validated tool outputs and produces the final user-facing answer.
6. **Conversation memory update**: user messages are stored before synthesis; assistant responses are added after synthesis, enabling follow-ups without repeating context.
7. **Daily logging**: orchestration metadata is appended to `logs/YYYY-MM-DD.md` via `log_orchestration_event(...)`.

## Tools: why we used them and how they’re designed

The system’s “capabilities” are implemented as tools for two reasons:

- **Grounding**: when a question needs real data (weather, location, daylight) or targeted sources (WikiHow steps, Wikipedia background), tools provide deterministic retrieval instead of asking the LLM to hallucinate.
- **Composability**: many survival questions are multi-intent (e.g., “shelter + fire + water + location constraints”). Tools allow the orchestrator to assemble an answer from multiple independent evidence channels.

All tools are described in `tools.py` with **`TOOL_SCHEMAS`**, which serves as the orchestrator’s contract:

- **Description and “use_when”**: helps the planner choose the right tool.
- **Required params**: enables automatic plan validation and parameter repair.
- **Validation rules**: enables guardrails to reject bad outputs and request retries.

This separation lets us improve tool quality independently from orchestration logic, while still enforcing consistent behavior.

## RAG subsystem (WikiHow) and the “Apple CLaRa” note

### What’s implemented

WikiHow retrieval is implemented as a local RAG pipeline:

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector store**: Chroma persisted in `vector_db/` (built by `build_vector_store.py`)
- **Adaptive retrieval** (all in `tools.py`):
  - **Standard**: embed query → similarity search.
  - **HyDE**: generate hypothetical WikiHow-style snippets with the LLM, embed them, average vectors, then search by vector. This improves semantic alignment between user questions and instructional text.
  - **Multi-query + reranking**: expand the query into multiple variations, retrieve more candidates, deduplicate, then rerank with the LLM for precision.

The orchestrator chooses among these based on query complexity (simple queries stay fast; complex ones spend more compute for better recall/precision).

### “Apple CLaRa RAG”

In this repo, **CLaRa appears as a research reference** in `RAG_IMPROVEMENTS.md` (continuous latent reasoning bridging retrieval and generation). We used it as **design inspiration** for “reasoning + retrieval as a coupled system,” but we did **not** implement a dedicated CLaRa module. The implemented approach mirrors the same motivation via:

- explicit planning + tool routing (orchestrator),
- improved retrieval robustness (HyDE/multi-query),
- quality gating and retries (guardrails),
- and final synthesis constrained to validated evidence.

## NVIDIA-style orchestration: design intent

The orchestration module is explicitly structured as:

- **Orchestrator (Brain)**: plans tool calls with a strict JSON schema and enforces “tool-first” behavior for location and how-to queries.
- **Worker (Body)**: executes tool calls with parallelism for independent calls (same priority).
- **Guardrail (Quality Control)**: validates tool outputs and triggers retries; includes an LLM-based relevance check modeled after NeMo Guardrails “self-check” patterns.

This design keeps failure modes localized: if a tool returns garbage, we retry the tool rather than letting low-quality data pollute the final answer.

## Thought process / design tradeoffs

- **Local-first**: Ollama + local Chroma means reproducible behavior without external paid APIs for the core reasoning/retrieval loop.
- **LLM where it’s strongest**: planning, query rewriting (HyDE/multi-query), and synthesis; not raw factual storage.
- **Fail-safe defaults**: if planning fails, the orchestrator falls back to safe baseline tools; if HyDE/multi-query fails, retrieval falls back to standard similarity search.
- **Observability**: daily markdown logs make it easy to audit tool usage, latency, and retries during development and demos.


