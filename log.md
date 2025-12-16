# Human Knowledge Preserver - Development Log

## December 12, 2025

### Project Overview
Transforming the WikiHow expert assistant chatbot into a comprehensive "Human Knowledge Preserver" - a survival guide system designed to help a small group of humans rebuild society if anything ever happens to humanity.

---

### Session 1: Tool-Calling Implementation

#### Goal
Add 4 tool-calling functions to the existing midterm project to enable the chatbot to answer more complex queries about survival, rebuilding, and practical life skills.

#### Tools Being Implemented

| Tool | Type | Purpose | API |
|------|------|---------|-----|
| `search_wikihow` | RAG | Practical how-to guides from WikiHow | Local ChromaDB |
| `search_wikipedia` | External API | Encyclopedic knowledge, science, history | wikipedia-api (free) |
| `get_weather` | External API | Weather conditions for planning | wttr.in (free, no key) |
| `get_location_info` | External API | Terrain, resources, coordinates | Nominatim/OpenStreetMap (free) |

#### Design Rationale
These 4 tools work together as part of a bigger pipeline:
1. **WikiHow RAG** provides practical step-by-step instructions
2. **Wikipedia** provides scientific background and encyclopedic knowledge
3. **Weather API** enables planning for agriculture, shelter, and travel
4. **Geolocation API** helps find resources like water sources and understand terrain

This combination allows the chatbot to answer complex survival questions like:
- "How do I purify water in the wilderness?" → RAG + Wikipedia
- "Is it safe to plant crops this week in Dublin?" → Weather + RAG
- "Where can I find fresh water near Cork?" → Geolocation + RAG

---

### Changes Made

#### 1. Created `tools.py`
- Defined 4 tool functions using LangChain's `@tool` decorator
- `search_wikihow`: Wraps existing ChromaDB retrieval
- `search_wikipedia`: Uses wikipedia-api package for encyclopedic knowledge
- `get_weather`: Uses wttr.in free API for weather data
- `get_location_info`: Uses Nominatim/OpenStreetMap for geolocation

#### 2. Refactored `app.py`
- Completely rewrote to use a 3-step tool-calling pipeline:
  1. **decide_tools()**: LLM analyzes the query and picks which tools to use
  2. **run_tools()**: Actually executes the selected tools and gets real results
  3. **synthesize_response()**: LLM combines all tool results into a final answer
- Tools are ACTUALLY executed - not just formatted as fake calls
- Clean Streamlit UI with tool visibility toggle
- Spinner shows progress through each step

#### 3. Dependencies Added
- `wikipedia-api`: For Wikipedia article fetching
- `requests`: For HTTP calls to external APIs
- Updated requirements in environment

---

### Architecture

```
User Query
    ↓
LangChain Agent (Ollama/llama3)
    ↓
Tool Selection (automatic based on query)
    ├── search_wikihow (ChromaDB RAG)
    ├── search_wikipedia (External API)
    ├── get_weather (External API)
    └── get_location_info (External API)
    ↓
Response Synthesizer
    ↓
Comprehensive Survival Guide Response
```

---

### Testing Notes
- **WikiHow RAG Tool**: ✅ Working - Returns relevant content from ChromaDB vector store
- **Wikipedia API Tool**: ✅ Working - Returns encyclopedic summaries (tested with "water purification")
- **Weather API Tool**: ✅ Working - Returns current conditions and 3-day forecast (tested with "Dublin")
- **Geolocation API Tool**: ✅ Working - Returns coordinates and location info (may timeout on slow networks)
- **LLM Tool Calling**: ✅ Working - LLM correctly formats tool calls in expected JSON format

#### Test Results:
```
Wikipedia API Response:
"Water purification is the process of removing undesirable chemicals, 
biological contaminants, suspended solids, and gases from water..."

Weather API Response:
"Dublin, Ireland - Temperature: 7°C, Conditions: Clear, 
Humidity: 81%, 3-Day Forecast available..."

LLM Tool Call Response:
<tool_call>
{"tool": "search_wikipedia", "input": "water purification"}
</tool_call>
```

---

