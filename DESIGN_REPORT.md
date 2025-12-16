# Human Knowledge Preserver: Design Report

## Project Overview

The **Human Knowledge Preserver** is a tool-augmented survival knowledge assistant that grounds answers in retrieved documents and validated tool outputs rather than LLM-generated "facts." Core philosophy: **use the LLM for planning and synthesis, but rely on tools + retrieval for factual accuracy**.

---

## 1. Tool Calling Architecture

### Why Tools?
Survival queries are inherently **multi-intent** ("What's the weather in Cork, sunrise time, and how do I purify water?"). Each piece requires different data sources—weather from APIs, sunrise from astronomical calculations, purification from procedural knowledge. Rather than forcing the LLM to hallucinate this data, we delegate each capability to a **dedicated tool** that returns deterministic, validated results.

### The Tool Schema Contract
Every tool is registered in `TOOL_SCHEMAS` (defined in `tools.py`), creating a formal contract between the orchestrator and execution layer:

```python
"search_wikihow": {
    "description": "Search WikiHow for practical how-to guides...",
    "required_params": ["query"],
    "param_types": {"query": "str"},
    "param_extraction": "search_terms",
    "validation": {
        "min_length": 50,
        "must_not_contain": ["minecraft", "video game", "fortnite"],
        "relevance_check": True
    },
    "use_when": ["how to", "step-by-step", "practical skills", "diy"]
}
```

| Schema Field | Purpose |
|--------------|---------|
| `description` + `use_when` | Guides the Orchestrator's intent routing—matching user phrases to appropriate tools |
| `required_params` / `param_types` | Enables automatic plan validation; the Orchestrator repairs missing parameters before execution |
| `param_extraction` | Tells the planner *how* to extract values (e.g., `location_name` vs `numeric_extraction`) |
| `validation.min_length` | Guardrail rejects results below threshold and triggers retry |
| `validation.must_not_contain` | Filters video-game content from survival results (a real problem with WikiHow data) |
| `validation.relevance_check` | Optional LLM-based check for semantic relevance to the original query |

### Tool Categories
The system exposes **11 tools** across four categories:

| Category | Tools | Data Source |
|----------|-------|-------------|
| **Knowledge Retrieval** | `search_wikihow`, `search_wikipedia` | Local RAG (Chroma), Wikipedia API |
| **Location-Aware** | `get_weather`, `get_location_info`, `get_daylight_info`, `get_astronomy_info` | External APIs (geocoding, weather, astronomy) |
| **Domain-Specific** | `search_edible_plants`, `prioritize_survival_skills` | Nutrition API, Rule-of-3s logic |
| **Utility** | `calculate_resources`, `track_skill`, `create_offline_guide` | Computation, session state, template generation |

### Composability in Action
For a query like *"I'm stranded in Dublin with 3 people for 5 days—what do I need?"*, the Orchestrator's plan might include:
- `get_weather(location="Dublin")` — current conditions
- `get_daylight_info(location="Dublin")` — available working hours
- `calculate_resources(people="3", days="5")` — water/food requirements
- `search_wikihow(query="survival shelter building")` — procedural knowledge

All four run in parallel (same priority), and the synthesis step combines their validated outputs into a coherent answer.

---

## 2. HyDE RAG (Hypothetical Document Embeddings)

Traditional vector search embeds the user **question** and finds similar chunks—but questions and instructional documents occupy different embedding regions. HyDE closes this gap:

1. **Generate hypothetical answers**: LLM produces WikiHow-style snippets that *would* answer the query
2. **Embed and average**: These documents match corpus writing style; averaging captures "answer space"
3. **Search by that vector**: Retrieval aligns with actual document content

The Orchestrator selects strategy based on query complexity: **standard** (fast), **hyde_only** (medium), or **multi_query_with_reranking** (high-precision for comparative queries).

---

## 3. NVIDIA-Style Tool Orchestration

Inspired by NVIDIA's "Brain & Body" pattern, the pipeline splits into three explicit components:

| Component | Role |
|-----------|------|
| **Orchestrator (Brain)** | Analyzes query, emits strict JSON plan with tools, params, and priorities |
| **Worker (Body)** | Executes mechanically; parallelizes same-priority calls via ThreadPoolExecutor |
| **Guardrail (QC)** | Validates outputs against schema rules; triggers retry queue if validation fails |

This separation makes failures **debuggable**: bad tool output is caught *before* synthesis, the JSON plan is logged for auditing, and retries are bounded (`max_retries=2`). The `ConversationMemory` class tracks entities across turns, enabling follow-ups like "What about Cork?" to reuse prior intent patterns.

---

## Key Trade-offs

- **Local-first** (Ollama + Chroma): Reproducible demos without paid APIs
- **LLM for planning, not facts**: Tools provide grounding; LLM synthesizes
- **Fail-safe defaults**: HyDE/planning failures fall back to standard retrieval
- **Observability**: Daily logs (`logs/YYYY-MM-DD.md`) make tool usage auditable
