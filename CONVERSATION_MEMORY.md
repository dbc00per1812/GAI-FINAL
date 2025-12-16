# Conversational Memory System

## Overview

The Human Knowledge Preserver now includes multi-turn conversation memory, enabling natural follow-up queries across 5-7 message turns without requiring users to re-specify their requirements.

## Features

### 1. Entity Tracking

The system automatically extracts and tracks:
- **Locations**: Capitalized place names (Dublin, Bloomington, Cork)
- **Topics**: Survival keywords (shelter, water, fire, food, first_aid, navigation)
- **Quantities**: Numbers with units (5 people, 7 days)
- **Skills**: Mentioned survival skills
- **Plants**: Plant names for foraging queries

### 2. Follow-up Detection

Recognizes follow-up patterns:
- "what about [location]"
- "how about [topic]"
- "same for [context]"
- "do that for [new parameter]"
- "also", "instead", "but in", "now", "then"

### 3. Context-Aware Planning

The Orchestrator uses conversation history to:
- Understand what was just discussed
- Identify follow-up queries
- Reuse successful tool patterns with new parameters
- Maintain consistency across related queries

### 4. Natural Synthesis

Responses maintain consistent structure across follow-ups WITHOUT meta-commentary:
- ❌ "As I mentioned before..."
- ❌ "Following up on your Dublin question..."
- ✅ Natural, direct answers with similar structure

## Example Usage

**Turn 1:**
```
User: "How can I set up a good shelter in Dublin with food and water and fire. 
       I want to make sure the weather will be ok too"

System extracts:
- Location: Dublin
- Topics: shelter, water, fire, food
- Intent: Multi-requirement survival planning

Tools selected:
- get_weather(Dublin)
- get_location_info(Dublin)
- search_wikihow(shelter)
- search_wikihow(water purification)
- search_wikihow(fire starting)
```

**Turn 2:**
```
User: "what about in bloomington indiana"

System detects:
- Follow-up query: Yes
- Previous location: Dublin
- New location: Bloomington
- Previous topics: shelter, water, fire, food

Orchestrator reasoning:
"User wants same information (shelter, water, fire, weather) but for Bloomington 
instead of Dublin. Reuse same tool pattern with new location parameter."

Tools selected:
- get_weather(Bloomington)
- get_location_info(Bloomington)
- search_wikihow(shelter)  [same as before]
- search_wikihow(water purification)  [same as before]
- search_wikihow(fire starting)  [same as before]
```

## Technical Details

### ConversationMemory Class

```python
class ConversationMemory:
    def __init__(self, max_history: int = 7)
    
    # Core methods
    def add_message(role: str, content: str)
    def get_context_summary() -> dict
    def get_last_location() -> str | None
    def get_last_topics() -> list
    def is_follow_up_query(query: str) -> bool
    def clear()
```

### Memory Limits

- **Max history**: 7 message pairs (14 total messages)
- **Locations kept**: Last 3 mentioned
- **Topics kept**: Last 5 discussed
- **Context window**: Last 4 messages shown to Orchestrator

### Persistence

- Memory stored in `st.session_state.pipeline`
- Persists across chat turns until "Clear Chat"
- Clear Chat button now also clears conversation memory
- Each query adds to memory after validation
- Response added to memory after synthesis

## Debug Mode

Enable "Show orchestration details" in sidebar to see:
- **Is Follow-up**: Whether query was detected as follow-up
- **Conversation Context**: Message count, locations, topics
- **Orchestrator Reasoning**: How context influenced tool selection

## Configuration

Edit in `orchestrator.py`:

```python
# Change memory window size
memory = ConversationMemory(max_history=10)  # Default: 7

# Change entity limits
# In ConversationMemory._extract_entities():
if len(self.entities["locations"]) > 3:  # Default: 3
if len(self.entities["topics"]) > 5:     # Default: 5
```

## Architecture Flow

```
User Query
    ↓
ConversationMemory
    → Extract entities (locations, topics, quantities)
    → Detect follow-up patterns
    → Build context summary
    ↓
Orchestrator (with context)
    → Receives last 4 messages
    → Sees extracted entities
    → Identifies follow-up intent
    → Plans tools (reuse pattern if follow-up)
    ↓
Worker → Guardrail → Validation
    ↓
Synthesizer (with context)
    → Subtle context hints (no meta-commentary)
    → Natural response structure
    → Maintains consistency
    ↓
Memory Updated
    → User query added
    → Assistant response added
    → Ready for next turn
```

## Benefits

1. **Reduced Repetition**: Users don't re-specify requirements
2. **Natural Conversation**: Feels like talking to a knowledgeable assistant
3. **Consistent Answers**: Follow-ups maintain structure and quality
4. **Context Awareness**: System remembers what was discussed
5. **Smart Tool Selection**: Reuses successful patterns automatically

## Version

Human Knowledge Preserver v4.1 (Conversational Memory)

