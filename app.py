"""
Human Knowledge Preserver - A Survival Knowledge Chatbot

Designed to help humanity rebuild society with comprehensive knowledge
from WikiHow, Wikipedia, weather data, and geographical information.

Uses NVIDIA-style orchestration for intelligent tool selection and validation.
"""

import streamlit as st
from langchain_community.llms import Ollama
from tools import (
    search_wikihow, search_wikipedia, get_weather, get_location_info,
    get_daylight_info, get_astronomy_info, search_edible_plants,
    prioritize_survival_skills, calculate_resources, track_skill, create_offline_guide,
    set_llm_for_hyde, set_llm_for_hyde_generation
)
from orchestrator import OrchestrationPipeline, log_orchestration_event

st.set_page_config(
    page_title="Human Knowledge Preserver",
    page_icon="📚",
    layout="wide"
)

# Tool registry
TOOLS = {
    "search_wikihow": search_wikihow,
    "search_wikipedia": search_wikipedia,
    "get_weather": get_weather,
    "get_location_info": get_location_info,
    "get_daylight_info": get_daylight_info,
    "get_astronomy_info": get_astronomy_info,
    "search_edible_plants": search_edible_plants,
    "prioritize_survival_skills": prioritize_survival_skills,
    "calculate_resources": calculate_resources,
    "track_skill": track_skill,
    "create_offline_guide": create_offline_guide
}


@st.cache_resource
def load_llm():
    llm = Ollama(model="llama3", temperature=0.2)
    # Set LLM for HyDE retrieval
    set_llm_for_hyde(llm)
    # Prefer a faster model for HyDE generation (keeps p95 down)
    try:
        hyde_llm = Ollama(model="qwen3:4b", temperature=0.4)
        set_llm_for_hyde_generation(hyde_llm)
    except Exception:
        # Fallback: use main llm for HyDE if fast model unavailable
        set_llm_for_hyde_generation(llm)
    return llm


def get_pipeline(llm):
    """Get or create the orchestration pipeline with persistent memory."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = OrchestrationPipeline(llm, TOOLS, max_retries=2)
    return st.session_state.pipeline


def synthesize_response(llm, query: str, tool_results: dict, plan: dict = None, context: dict = None) -> str:
    """Have the LLM synthesize a final response from validated tool results with conversation context."""
    
    # Format tool results
    results_text = ""
    for call_id, data in tool_results.items():
        tool_name = data.get("name", "unknown_tool")
        tool_label = tool_name.replace("search_", "").replace("get_", "").title()
        result_content = data.get("result", str(data)) if isinstance(data, dict) else str(data)
        results_text += f"\n\n=== {tool_label} ({call_id}) ===\n{result_content[:2000]}"
    
    # Build context section (naturally, without meta-commentary)
    context_hints = ""
    if context:
        # Add subtle hints about conversation context for natural continuation
        if context.get("locations"):
            recent_locations = context["locations"][-2:]  # Last 2 locations
            if len(recent_locations) > 1:
                context_hints += f"Note: User has asked about {recent_locations[0]} and now {recent_locations[-1]}.\n"
        
        if context.get("topics"):
            topics = context["topics"][-3:]
            if topics:
                context_hints += f"Topics of interest: {', '.join(topics)}.\n"
        
        if plan and plan.get("is_follow_up"):
            context_hints += "This is a follow-up question - maintain consistency with previous response structure.\n"
    
    prompt = f"""You are the Human Knowledge Preserver. Answer this question using the information provided.

Question: {query}
{context_hints}
Available Information:
{results_text}

Instructions:
1. Give a DIRECT, PRACTICAL answer to the question
2. Use ALL the validated information provided - it has been quality-checked
3. Combine information from multiple sources when relevant
4. Provide specific steps, locations, or details when possible
5. Include safety warnings when appropriate
6. If location-specific data was retrieved (weather, coordinates), USE it in your answer
7. Structure your answer naturally - if this is a follow-up about a new location, provide similar information as before but DON'T say "like I mentioned before" or reference the previous conversation
8. Cite sources (e.g., "According to WikiHow..." or "Wikipedia explains...")
9. NEVER mention Minecraft, video games, or fictional content - this is real-world survival info

Give a comprehensive, practical answer:"""

    return llm.invoke(prompt)


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.header("🛠️ Available Tools")
    st.markdown("""
    **WikiHow** 📖 - Practical guides
    
    **Wikipedia** 🌐 - Scientific knowledge
    
    **Weather** 🌤️ - Conditions & forecasts
    
    **Location** 🗺️ - Geography & resources
    
    **Daylight** ☀️ - Sunrise/sunset times
    
    **Astronomy** 🌙 - Moon phase & navigation
    
    **Edible Plants** 🌿 - Foraging & nutrition
    
    **Survival Priority** 🎯 - Emergency planning
    
    **Resources** 📊 - Supply calculations
    
    **Track Skill** 🏆 - Log your progress
    
    **Offline Guide** 📄 - Printable references
    """)
    
    st.divider()
    
    st.header("💡 Try asking:")
    st.markdown("""
    - How do I purify water?
    - What's the weather in Dublin?
    - What time is sunrise in Dublin?
    - What's the moon phase in Cork?
    - Is dandelion edible?
    - Calculate water for 5 people for 7 days
    - Prioritize survival if stranded in cold
    - Track my fire starting skill
    - Give me an offline water guide
    """)
    
    st.divider()
    
    # Orchestration debug toggle
    st.header("🔧 Debug Options")
    show_tools = st.checkbox("Show tool details", value=True)
    debug_mode = st.checkbox("Show orchestration details", value=False)
    
    st.divider()
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        # Also clear conversation memory
        if "pipeline" in st.session_state:
            st.session_state.pipeline.memory.clear()
        st.rerun()

# =============================================================================
# MAIN UI
# =============================================================================
st.title("📚 Human Knowledge Preserver")
st.caption("Preserving human knowledge for rebuilding society | Enhanced RAG v5.0 | NVIDIA Orchestration")

# Initialize
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "tools_used" in msg and msg["tools_used"] and show_tools:
            with st.expander("🔧 Tools Used"):
                # Group by tool name for non-debug view
                grouped = {}
                for call_id, data in msg["tools_used"].items():
                    name = data.get("name", "unknown_tool")
                    grouped.setdefault(name, []).append((call_id, data))
                for tool_name, calls in grouped.items():
                    st.markdown(f"**{tool_name}** → {len(calls)} call(s)")
                    if debug_mode:
                        for call_id, data in calls:
                            params = data.get("params", {})
                            param_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "N/A"
                            exec_time = data.get("execution_time", 0)
                            st.markdown(f"- `{call_id}` `{param_str}` ({exec_time:.2f}s)")

# =============================================================================
# CHAT INPUT & ORCHESTRATION
# =============================================================================
if prompt := st.chat_input("Ask about survival, skills, weather, locations..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response using orchestration pipeline
    with st.chat_message("assistant"):
        llm = load_llm()
        pipeline = get_pipeline(llm)  # Get persistent pipeline with memory
        
        # Phase 1: Orchestration (Planning)
        with st.spinner("🧠 Orchestrator analyzing query..."):
            orchestration_result = pipeline.run(prompt)
        
        plan = orchestration_result.get("plan", {})
        
        validated_results = orchestration_result.get("results", {})
        retry_count = orchestration_result.get("retry_count", 0)
        execution_time = orchestration_result.get("execution_time", 0)
        conversation_context = orchestration_result.get("context", {})
        
        # Log the orchestration event
        try:
            log_orchestration_event(orchestration_result)
        except Exception:
            pass  # Don't fail if logging fails
        
        # Show debug info if enabled
        if debug_mode:
            with st.expander("🧠 Orchestrator Reasoning", expanded=True):
                st.markdown(f"**Reasoning:** {plan.get('reasoning', 'N/A')}")
                st.markdown(f"**Location Detected:** {plan.get('location_detected', 'None')}")
                st.markdown(f"**Is Follow-up:** {plan.get('is_follow_up', False)}")
                st.markdown(f"**Intents:** {', '.join(plan.get('intents', []))}")
                st.markdown(f"**Tools Planned:** {len(plan.get('tools', []))}")
                
                # Show complexity analysis
                complexity = plan.get("complexity_analysis", {})
                if complexity:
                    st.markdown("**Query Complexity Analysis:**")
                    st.markdown(f"- Level: {complexity.get('complexity_level', 'unknown').upper()}")
                    st.markdown(f"- Score: {complexity.get('complexity_score', 0)}/8")
                    st.markdown(f"- Strategy: {plan.get('recommended_retrieval_strategy', 'standard')}")
                    if complexity.get('indicators'):
                        st.markdown(f"- Indicators: {', '.join(complexity['indicators'])}")
                
                if plan.get("tools"):
                    st.json(plan["tools"])
                
                # Show conversation context
                if conversation_context.get("message_count", 0) > 0:
                    st.markdown("**Conversation Context:**")
                    st.markdown(f"- Messages: {conversation_context['message_count']}")
                    if conversation_context.get("locations"):
                        st.markdown(f"- Locations: {', '.join(conversation_context['locations'])}")
                    if conversation_context.get("topics"):
                        st.markdown(f"- Topics: {', '.join(conversation_context['topics'])}")
            
            with st.expander("🛡️ Guardrail Validation"):
                st.markdown(f"**Retries:** {retry_count}")
                st.markdown(f"**Execution Time:** {execution_time:.2f}s")
                st.markdown(f"**Validated Results:** {len(validated_results)}")
                
                failed = orchestration_result.get("failed_validations", [])
                if failed:
                    st.markdown("**Validation Log:**")
                    for log_entry in failed:
                        status_icon = "✅" if log_entry.get("status") == "passed" else "❌"
                        st.markdown(f"{status_icon} {log_entry.get('tool', 'Unknown')}: {log_entry.get('status', 'Unknown')}")
                        if log_entry.get("issues"):
                            for issue in log_entry["issues"]:
                                st.markdown(f"  - {issue}")

            with st.expander("🧵 Execution Trace (per call)"):
                # Show per-call timings and overlap evidence (parallelism)
                calls = []
                for call_id, data in validated_results.items():
                    calls.append({
                        "call_id": call_id,
                        "tool": data.get("name", "unknown_tool"),
                        "started_at": data.get("started_at"),
                        "finished_at": data.get("finished_at"),
                        "execution_time": data.get("execution_time", 0),
                        "params": data.get("params", {}),
                    })
                calls.sort(key=lambda x: (x["started_at"] or "", x["call_id"]))

                if calls:
                    # crude parallelism indicator: count overlaps
                    overlaps = 0
                    parsed = []
                    from datetime import datetime as _dt
                    for c in calls:
                        try:
                            s = _dt.fromisoformat(c["started_at"]) if c["started_at"] else None
                            e = _dt.fromisoformat(c["finished_at"]) if c["finished_at"] else None
                        except Exception:
                            s, e = None, None
                        parsed.append((s, e, c))
                    for i in range(len(parsed)):
                        s1, e1, _ = parsed[i]
                        if not s1 or not e1:
                            continue
                        for j in range(i + 1, len(parsed)):
                            s2, e2, _ = parsed[j]
                            if not s2 or not e2:
                                continue
                            if s1 < e2 and s2 < e1:
                                overlaps += 1
                                break

                    st.markdown(f"**Calls:** {len(calls)} | **Overlap Evidence:** {overlaps} overlapping call(s)")
                    for c in calls:
                        param_str = ", ".join(f"{k}={v}" for k, v in (c["params"] or {}).items()) if c["params"] else "N/A"
                        st.markdown(
                            f"- `{c['call_id']}` **{c['tool']}** `{param_str}` "
                            f"start={c['started_at']} end={c['finished_at']} dur={c['execution_time']:.2f}s"
                        )
                else:
                    st.caption("No validated tool calls to trace.")
        
        # Phase 2: Synthesis
        if validated_results:
            with st.spinner("📝 Synthesizing response..."):
                response = synthesize_response(llm, prompt, validated_results, plan, conversation_context)
            
            # Add response to conversation memory
            pipeline.add_response_to_memory(response)
            
            st.markdown(response)
            
            # Show tools used (non-debug mode)
            if show_tools and validated_results:
                with st.expander("🔧 Tools Used"):
                    grouped = {}
                    for call_id, data in validated_results.items():
                        name = data.get("name", "unknown_tool")
                        grouped.setdefault(name, []).append((call_id, data))

                    for tool_name, calls in grouped.items():
                        st.markdown(f"**{tool_name}** → {len(calls)} call(s)")
                        if debug_mode:
                            for call_id, data in calls:
                                params = data.get("params", {})
                                param_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "N/A"
                                exec_time = data.get("execution_time", 0)
                                st.markdown(f"- `{call_id}` `{param_str}` ({exec_time:.2f}s)")
                                result_content = data.get("result", "")
                                if result_content:
                                    result_preview = result_content[:500] + "..." if len(str(result_content)) > 500 else result_content
                                    st.code(result_preview, language="text")
                        else:
                            # Non-debug: show only params for the first call
                            call_id, data = calls[0]
                            params = data.get("params", {})
                            param_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "N/A"
                            exec_time = data.get("execution_time", 0)
                            st.markdown(f"- `{call_id}` `{param_str}` ({exec_time:.2f}s)")
                    
                    # Show execution summary
                    st.divider()
                    st.caption(f"⏱️ Total: {execution_time:.2f}s | 🔄 Retries: {retry_count}")
            
            st.session_state.messages.append({
                "role": "assistant", 
                "content": response,
                "tools_used": validated_results,
                "plan": plan,
                "retry_count": retry_count
            })
        else:
            # No validated results - try direct response
            with st.spinner("💭 Thinking..."):
                response = llm.invoke(f"Answer this survival/knowledge question helpfully and practically: {prompt}")
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

# =============================================================================
# FOOTER
# =============================================================================
st.divider()
st.caption("🌍 Human Knowledge Preserver v5.0 | Enhanced RAG with HyDE | NVIDIA-style Orchestration | 11 Tools")
