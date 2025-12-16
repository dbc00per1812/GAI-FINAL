"""
NVIDIA-Style Tool Orchestration System

This module implements the "Brain & Body" architecture:
- Orchestrator (The Brain): Analyzes, plans, and routes requests
- Worker (The Body): Executes tools with given parameters
- Guardrail (Quality Control): Validates results and triggers retries

Based on NVIDIA ToolOrchestra and NeMo Guardrails research.
"""

import json
import re
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tools import TOOL_SCHEMAS, rag_strategy_context, get_rag_stats_snapshot


# =============================================================================
# CONVERSATION MEMORY CLASS - Context Tracking
# =============================================================================
class ConversationMemory:
    """
    Tracks conversation state across multiple turns for context-aware responses.
    Maintains last 5-7 messages and extracts entities, topics, and preferences.
    """
    
    def __init__(self, max_history: int = 7):
        """
        Initialize conversation memory.
        
        Args:
            max_history: Maximum number of message pairs to keep
        """
        self.max_history = max_history
        self.messages = []  # List of {"role": "user/assistant", "content": str}
        self.entities = {
            "locations": [],  # Locations mentioned
            "topics": [],  # Topics discussed (shelter, water, fire, etc.)
            "quantities": {},  # Numbers mentioned (people, days)
            "plants": [],  # Plants mentioned
            "skills": []  # Skills mentioned
        }
        self.active_task = None  # Current task/goal
        self.preferences = {}  # User preferences
    
    def add_message(self, role: str, content: str):
        """Add a message to history and update entities."""
        self.messages.append({"role": role, "content": content})
        
        # Keep only last max_history messages
        if len(self.messages) > self.max_history * 2:  # 2 per turn (user + assistant)
            self.messages = self.messages[-(self.max_history * 2):]
        
        # Extract entities from user messages
        if role == "user":
            self._extract_entities(content)
    
    def _extract_entities(self, text: str):
        """Extract entities from text using heuristics."""
        words = text.split()
        
        # Extract locations (capitalized words)
        potential_locations = [
            w.strip(",.?!") for w in words 
            if w[0].isupper() and len(w) > 2 
            and w.lower() not in ["i", "how", "what", "where", "when", "why", "the", "can", "do"]
        ]
        for loc in potential_locations:
            if loc not in self.entities["locations"]:
                self.entities["locations"].append(loc)
                # Keep only last 3 locations
                if len(self.entities["locations"]) > 3:
                    self.entities["locations"] = self.entities["locations"][-3:]
        
        # Extract survival topics
        text_lower = text.lower()
        topic_keywords = {
            "shelter": ["shelter", "tent", "lean-to", "building", "structure"],
            "water": ["water", "purify", "drinking", "hydration"],
            "fire": ["fire", "flames", "burning", "campfire", "ignite"],
            "food": ["food", "eat", "forage", "hunt", "cook", "meal"],
            "first_aid": ["first aid", "medical", "injury", "wound", "bandage"],
            "navigation": ["navigation", "direction", "compass", "map", "navigate"]
        }
        
        for topic, keywords in topic_keywords.items():
            if any(kw in text_lower for kw in keywords):
                if topic not in self.entities["topics"]:
                    self.entities["topics"].append(topic)
        
        # Keep only last 5 topics
        if len(self.entities["topics"]) > 5:
            self.entities["topics"] = self.entities["topics"][-5:]
        
        # Extract quantities
        import re
        numbers = re.findall(r'\b(\d+)\s*(people|person|days|day|weeks|week)\b', text_lower)
        for num, unit in numbers:
            unit_normalized = unit.rstrip('s')  # Remove plural
            self.entities["quantities"][unit_normalized] = num
    
    def get_context_summary(self) -> dict:
        """Get a summary of the current conversation context."""
        return {
            "recent_messages": self.messages[-6:] if len(self.messages) > 6 else self.messages,
            "locations": self.entities["locations"],
            "topics": self.entities["topics"],
            "quantities": self.entities["quantities"],
            "message_count": len(self.messages)
        }
    
    def get_last_location(self) -> str | None:
        """Get the most recently mentioned location."""
        return self.entities["locations"][-1] if self.entities["locations"] else None
    
    def get_last_topics(self) -> list:
        """Get the most recent topics discussed."""
        return self.entities["topics"][-3:] if self.entities["topics"] else []
    
    def is_follow_up_query(self, query: str) -> bool:
        """Detect if this is a follow-up query (e.g., 'what about X')."""
        query_lower = query.lower()
        follow_up_patterns = [
            "what about", "how about", "and in", "same for", "do that for",
            "also", "instead", "but in", "now", "then"
        ]
        return any(pattern in query_lower for pattern in follow_up_patterns)
    
    def clear(self):
        """Clear conversation memory."""
        self.messages = []
        self.entities = {
            "locations": [],
            "topics": [],
            "quantities": {},
            "plants": [],
            "skills": []
        }
        self.active_task = None
        self.preferences = {}


# =============================================================================
# ORCHESTRATOR CLASS - The Brain
# =============================================================================
class Orchestrator:
    """
    The planning component that analyzes queries and creates tool execution plans.
    Uses Chain-of-Thought (CoT) reasoning before tool selection.
    Context-aware: Uses conversation memory for multi-turn conversations.
    """
    
    def __init__(self, llm, model_name: str = "llama3", memory: ConversationMemory = None):
        """
        Initialize the Orchestrator.
        
        Args:
            llm: LangChain LLM instance
            model_name: Name of the model for logging purposes
            memory: ConversationMemory instance for context tracking
        """
        self.llm = llm
        self.model_name = model_name
        self.tool_schemas = TOOL_SCHEMAS
        self.memory = memory
    
    def _build_tool_descriptions(self) -> str:
        """Build a formatted string of all available tools and their purposes."""
        descriptions = []
        for tool_name, schema in self.tool_schemas.items():
            use_when = ", ".join(schema.get("use_when", []))
            params = ", ".join(schema.get("required_params", []))
            descriptions.append(
                f"- {tool_name}({params}): {schema['description']}\n  Use when: {use_when}"
            )
        return "\n".join(descriptions)
    
    def _analyze_query_complexity(self, query: str) -> dict:
        """
        Analyze query complexity to determine optimal retrieval strategy.
        
        Args:
            query: User's natural language query
            
        Returns:
            dict: Complexity analysis with recommended strategy
        """
        query_lower = query.lower()
        
        # Complexity indicators
        complexity_score = 0
        indicators = []
        
        # 1. Length (longer queries = more complex)
        word_count = len(query.split())
        if word_count > 15:
            complexity_score += 2
            indicators.append("long_query")
        elif word_count > 8:
            complexity_score += 1
        
        # 2. Multiple questions or clauses
        question_marks = query.count('?')
        if question_marks > 1:
            complexity_score += 2
            indicators.append("multiple_questions")
        
        # 3. "And" or "or" connectors suggesting multiple intents
        connectors = ['and', ' or ', 'also', 'plus', 'additionally']
        if any(conn in query_lower for conn in connectors):
            complexity_score += 1
            indicators.append("multiple_intents")
        
        # 4. Specialized or technical terms
        technical_terms = ['specific', 'detailed', 'comprehensive', 'thorough', 'in-depth']
        if any(term in query_lower for term in technical_terms):
            complexity_score += 1
            indicators.append("detailed_request")
        
        # 5. Comparative or analytical questions
        comparative = ['compare', 'difference', 'versus', 'vs', 'better', 'best', 'which']
        if any(comp in query_lower for comp in comparative):
            complexity_score += 2
            indicators.append("comparative_query")
        
        # 6. Abstract or broad concepts
        abstract_terms = ['everything', 'all about', 'general', 'overview', 'basics']
        if any(term in query_lower for term in abstract_terms):
            complexity_score += 1
            indicators.append("broad_topic")
        
        # Determine complexity level and strategy
        if complexity_score >= 4:
            complexity_level = "high"
            recommended_strategy = "multi_query_with_reranking"
        elif complexity_score >= 2:
            complexity_level = "medium"
            recommended_strategy = "hyde_only"
        else:
            complexity_level = "low"
            recommended_strategy = "standard"
        
        return {
            "complexity_level": complexity_level,
            "complexity_score": complexity_score,
            "indicators": indicators,
            "recommended_strategy": recommended_strategy,
            "word_count": word_count
        }
    
    def plan(self, query: str) -> dict:
        """
        Analyze the query and create an execution plan.
        
        Uses Chain-of-Thought reasoning to:
        1. Analyze query complexity for optimal retrieval strategy
        2. Decompose the query into distinct intents
        3. Extract key parameters (locations, numbers, topics)
        4. Select appropriate tools with correct parameters
        5. Validate the plan before execution
        6. Consider conversation context for follow-up queries
        
        Args:
            query: The user's natural language query
            
        Returns:
            dict: Execution plan with reasoning, tools, parameters, and retrieval strategy
        """
        # Analyze query complexity
        complexity_analysis = self._analyze_query_complexity(query)
        
        tool_descriptions = self._build_tool_descriptions()
        
        # Build conversation context if available
        context_section = ""
        if self.memory:
            context = self.memory.get_context_summary()
            if context["message_count"] > 0:
                # Build context string
                recent_msgs = context["recent_messages"][-4:]  # Last 2 turns
                if recent_msgs:
                    context_section = "\nConversation Context:\n"
                    for msg in recent_msgs:
                        role = msg["role"].capitalize()
                        content_preview = msg["content"][:150]
                        context_section += f"{role}: {content_preview}...\n"
                
                # Add extracted entities
                if context["locations"]:
                    context_section += f"Previous locations: {', '.join(context['locations'])}\n"
                if context["topics"]:
                    context_section += f"Previous topics: {', '.join(context['topics'])}\n"
                if context["quantities"]:
                    qty_str = ", ".join(f"{k}={v}" for k, v in context["quantities"].items())
                    context_section += f"Previous quantities: {qty_str}\n"
                
                # Check if this is a follow-up
                if self.memory.is_follow_up_query(query):
                    context_section += "\n⚠️ This appears to be a FOLLOW-UP query. User is asking about a new location/context but expects SIMILAR information to what was just provided.\n"
        
        prompt = f"""You are the Orchestrator. You analyze requests and plan tool usage.
You do NOT execute tools. You ONLY create execution plans.

Available Tools:
{tool_descriptions}
{context_section}
Current User Query: "{query}"

Your Process:
1. CONTEXT: If there's conversation history, understand what was just discussed
2. DECONSTRUCT: What distinct pieces of information does the user need?
3. EXTRACT: Are there any specific locations, numbers, plant names, or topics mentioned?
4. FOLLOW-UP: If this is a follow-up (e.g., "what about X"), use the same tool pattern as before but with new parameters
5. SELECT: Which tools will provide the needed information? Match tools to each need.
6. VALIDATE: Will these parameters actually answer the question?

CRITICAL RULES:
- If a LOCATION is mentioned (city, country, place), you MUST use location-based tools (get_weather, get_location_info, get_daylight_info, get_astronomy_info) with that exact location
- For "how to" questions, use search_wikihow with SPECIFIC search terms (not the full question)
- For background knowledge, use search_wikipedia with a TOPIC (not a question)
- For calculate_resources, extract the NUMBER of people and days as separate values
- Each tool call needs its own specific, focused parameters
- FOLLOW-UPS: If user asks "what about X" or "same for Y", use the SAME tools but change the location/topic parameter

Output ONLY valid JSON in this exact format (no other text):
{{
    "reasoning": "Brief explanation of what user needs and why these tools",
    "location_detected": "City/Place name if mentioned, otherwise null",
    "quantities_detected": {{"people": "number or null", "days": "number or null"}},
    "intents": ["list", "of", "distinct", "user", "needs"],
    "is_follow_up": true/false,
    "tools": [
        {{"id": "call_1", "name": "tool_name", "params": {{"param": "value"}}, "priority": 1}},
        {{"id": "call_2", "name": "tool_name", "params": {{"param": "value"}}, "priority": 2}}
    ]
}}

Priority 1 = most important, execute first. Same priority = can run in parallel.
JSON:"""

        try:
            response = self.llm.invoke(prompt).strip()
            
            # Extract JSON from response (handle markdown code blocks)
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                plan = json.loads(json_match.group())
            else:
                # Fallback: try to parse the whole response
                plan = json.loads(response)
            
            # Validate plan structure
            plan = self._validate_plan(plan, query)
            plan["raw_response"] = response
            plan["timestamp"] = datetime.now().isoformat()
            
            # Add complexity analysis to plan
            plan["complexity_analysis"] = complexity_analysis
            plan["recommended_retrieval_strategy"] = complexity_analysis["recommended_strategy"]
            
            return plan
            
        except json.JSONDecodeError as e:
            # Fallback plan if JSON parsing fails
            return self._fallback_plan(query, str(e))
        except Exception as e:
            return self._fallback_plan(query, str(e))
    
    def _validate_plan(self, plan: dict, query: str) -> dict:
        """
        Validate and fix the execution plan.
        
        Args:
            plan: The parsed plan from LLM
            query: Original query for context
            
        Returns:
            dict: Validated and potentially corrected plan
        """
        # Ensure required fields exist
        if "tools" not in plan:
            plan["tools"] = []
        if "reasoning" not in plan:
            plan["reasoning"] = "No reasoning provided"
        if "intents" not in plan:
            plan["intents"] = []
        
        # Validate each tool call
        validated_tools = []
        call_counter = 0
        for tool_call in plan.get("tools", []):
            tool_name = tool_call.get("name", "")
            call_id = tool_call.get("id")
            
            # Skip invalid tool names
            if tool_name not in self.tool_schemas:
                continue
            
            schema = self.tool_schemas[tool_name]
            params = tool_call.get("params", {})
            
            # Ensure required params exist
            for req_param in schema.get("required_params", []):
                if req_param not in params or not params[req_param]:
                    # Try to extract from query or location_detected
                    if req_param == "location" and plan.get("location_detected"):
                        params[req_param] = plan["location_detected"]
                    elif req_param == "query":
                        # Generate a focused search query
                        params[req_param] = self._generate_search_query(query, tool_name)
                    elif req_param == "people" and plan.get("quantities_detected", {}).get("people"):
                        params[req_param] = plan["quantities_detected"]["people"]
                    elif req_param == "days" and plan.get("quantities_detected", {}).get("days"):
                        params[req_param] = plan["quantities_detected"]["days"]
            
            # Only add if we have all required params
            has_all_required = all(
                params.get(p) for p in schema.get("required_params", [])
            )
            
            if has_all_required:
                call_counter += 1
                if not call_id:
                    call_id = f"call_{call_counter}"
                validated_tools.append({
                    "id": call_id,
                    "name": tool_name,
                    "params": params,
                    "priority": tool_call.get("priority", 2)
                })
        
        # If no valid tools, add defaults
        if not validated_tools:
            validated_tools = [
                {"id": "call_1", "name": "search_wikihow", "params": {"query": self._generate_search_query(query, "search_wikihow")}, "priority": 1},
                {"id": "call_2", "name": "search_wikipedia", "params": {"query": self._generate_search_query(query, "search_wikipedia")}, "priority": 1}
            ]
        
        plan["tools"] = validated_tools
        plan["validated"] = True
        
        return plan
    
    def _generate_search_query(self, full_query: str, tool_name: str) -> str:
        """Generate a focused search query from the full user query."""
        # Remove question words and common phrases
        search_query = full_query.lower()
        remove_phrases = [
            "how do i", "how can i", "how to", "what is", "what are",
            "where is", "where can i", "when should i", "why does",
            "i want to", "i need to", "help me", "please", "tell me",
            "i want to make sure", "make sure"
        ]
        for phrase in remove_phrases:
            search_query = search_query.replace(phrase, "")
        
        # Clean up
        search_query = " ".join(search_query.split())
        search_query = search_query.strip("?.!, ")
        
        # For wikihow, focus on action words
        if tool_name == "search_wikihow":
            # Extract key survival terms
            survival_terms = ["shelter", "fire", "water", "food", "purify", "build", "find", "start", "make"]
            found_terms = [t for t in survival_terms if t in search_query]
            if found_terms:
                search_query = " ".join(found_terms[:3]) + " survival"
        
        return search_query if search_query else full_query[:50]
    
    def _fallback_plan(self, query: str, error: str) -> dict:
        """Generate a fallback plan when planning fails."""
        complexity_analysis = self._analyze_query_complexity(query)
        
        return {
            "reasoning": f"Fallback plan due to: {error}",
            "location_detected": None,
            "quantities_detected": {"people": None, "days": None},
            "intents": ["general_query"],
            "tools": [
                {"name": "search_wikihow", "params": {"query": self._generate_search_query(query, "search_wikihow")}, "priority": 1},
                {"name": "search_wikipedia", "params": {"query": self._generate_search_query(query, "search_wikipedia")}, "priority": 1}
            ],
            "validated": False,
            "fallback": True,
            "error": error,
            "timestamp": datetime.now().isoformat(),
            "complexity_analysis": complexity_analysis,
            "recommended_retrieval_strategy": complexity_analysis["recommended_strategy"]
        }


# =============================================================================
# WORKER CLASS - The Body
# =============================================================================
class Worker:
    """
    The execution component that runs tools with given parameters.
    Supports parallel execution for tools with the same priority.
    """
    
    def __init__(self, tools: dict, max_workers: int = 4):
        """
        Initialize the Worker.
        
        Args:
            tools: Dictionary mapping tool names to tool functions
            max_workers: Maximum parallel executions
        """
        self.tools = tools
        self.max_workers = max_workers
    
    def execute(self, tool_plan: list[dict]) -> dict:
        """
        Execute tools according to the plan.
        
        Tools with the same priority run in parallel.
        Tools with different priorities run sequentially by priority.
        
        Args:
            tool_plan: List of tool calls with name, params, priority
            
        Returns:
            dict: Results keyed by call_id with execution metadata
        """
        if not tool_plan:
            return {}
        
        # Group by priority
        priority_groups = {}
        for tool_call in tool_plan:
            priority = tool_call.get("priority", 2)
            if priority not in priority_groups:
                priority_groups[priority] = []
            priority_groups[priority].append(tool_call)
        
        # Execute in priority order
        all_results = {}
        for priority in sorted(priority_groups.keys()):
            group = priority_groups[priority]
            
            if len(group) == 1:
                # Single tool, run directly
                result = self._execute_single(group[0])
                all_results.update(result)
            else:
                # Multiple tools, run in parallel
                results = self._execute_parallel(group)
                all_results.update(results)
        
        return all_results
    
    def _execute_single(self, tool_call: dict) -> dict:
        """Execute a single tool call."""
        call_id = tool_call.get("id") or tool_call.get("call_id") or "call_unknown"
        tool_name = tool_call.get("name", "")
        params = tool_call.get("params", {})
        
        if tool_name not in self.tools:
            return {
                call_id: {
                    "success": False,
                    "result": f"Error: Unknown tool '{tool_name}'",
                    "name": tool_name,
                    "params": params,
                    "execution_time": 0,
                    "started_at": datetime.now().isoformat(),
                    "finished_at": datetime.now().isoformat()
                }
            }
        
        start_time = datetime.now()
        started_at = start_time.isoformat()
        try:
            tool_func = self.tools[tool_name]
            
            # Call tool with appropriate parameters
            if len(params) == 1:
                # Single parameter - pass the value directly
                result = tool_func.invoke(list(params.values())[0])
            else:
                # Multiple parameters - try to call with kwargs
                # But LangChain tools expect string input, so join params
                param_str = ", ".join(f"{k}={v}" for k, v in params.items())
                result = tool_func.invoke(param_str)
            
            execution_time = (datetime.now() - start_time).total_seconds()
            finished_at = datetime.now().isoformat()
            
            return {
                call_id: {
                    "success": True,
                    "result": result,
                    "name": tool_name,
                    "params": params,
                    "execution_time": execution_time,
                    "started_at": started_at,
                    "finished_at": finished_at
                }
            }
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            finished_at = datetime.now().isoformat()
            return {
                call_id: {
                    "success": False,
                    "result": f"Error: {str(e)}",
                    "name": tool_name,
                    "params": params,
                    "execution_time": execution_time,
                    "error_type": type(e).__name__,
                    "started_at": started_at,
                    "finished_at": finished_at
                }
            }
    
    def _execute_parallel(self, tool_calls: list[dict]) -> dict:
        """Execute multiple tool calls in parallel."""
        results = {}
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_tool = {
                executor.submit(self._execute_single, tc): tc.get("name", "")
                for tc in tool_calls
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_tool):
                tool_name = future_to_tool[future]
                try:
                    result = future.result()
                    results.update(result)
                except Exception as e:
                    results[tool_name] = {
                        "success": False,
                        "result": f"Error: {str(e)}",
                        "params": {},
                        "execution_time": 0,
                        "error_type": "ParallelExecutionError"
                    }
        
        return results


# =============================================================================
# GUARDRAIL CLASS - Quality Control
# =============================================================================
class Guardrail:
    """
    The validation component that checks tool results and triggers retries.
    Implements the "Self-Check" flow from NeMo Guardrails.
    """
    
    def __init__(self, llm, tool_schemas: dict = None):
        """
        Initialize the Guardrail.
        
        Args:
            llm: LangChain LLM instance for relevance checking
            tool_schemas: Tool schema definitions for validation rules
        """
        self.llm = llm
        self.tool_schemas = tool_schemas or TOOL_SCHEMAS
    
    def validate(self, query: str, tool_results: dict, plan: dict = None) -> dict:
        """
        Validate tool results and generate retry instructions if needed.
        
        Checks:
        1. Is the result empty or an error?
        2. Does it meet minimum length requirements?
        3. Does it contain expected content markers?
        4. Is it relevant to the original query? (LLM check)
        
        Args:
            query: Original user query
            tool_results: Results from Worker execution
            plan: Original execution plan (for context)
            
        Returns:
            dict: Validated results and retry queue
        """
        validated_results = {}
        retry_queue = []
        validation_log = []
        
        for call_id, result_data in tool_results.items():
            tool_name = result_data.get("name") or result_data.get("tool") or ""
            result = result_data.get("result", "")
            params = result_data.get("params", {})
            success = result_data.get("success", False)
            
            # Get validation rules for this tool
            schema = self.tool_schemas.get(tool_name, {})
            validation = schema.get("validation", {})
            
            # Run validation checks
            issues = []
            
            # Check 1: Execution success
            if not success:
                issues.append(f"execution_failed: {result}")
            
            # Check 2: Minimum length
            min_length = validation.get("min_length", 30)
            if len(str(result)) < min_length:
                issues.append(f"too_short: {len(result)} chars < {min_length} required")
            
            # Check 3: Error prefix
            if str(result).startswith("Error:") or str(result).startswith("Could not"):
                issues.append(f"error_response: {result[:100]}")
            
            # Check 4: Must contain markers
            must_contain = validation.get("must_contain", [])
            if must_contain:
                found_any = any(marker.lower() in str(result).lower() for marker in must_contain)
                if not found_any:
                    issues.append(f"missing_markers: expected one of {must_contain}")
            
            # Check 5: Must not contain (for filtering bad content)
            must_not_contain = validation.get("must_not_contain", [])
            for bad_term in must_not_contain:
                if bad_term.lower() in str(result).lower():
                    issues.append(f"contains_bad_content: found '{bad_term}'")
            
            # Check 6: Relevance check (LLM-based, only if other checks pass)
            if not issues and validation.get("relevance_check", False):
                is_relevant, relevance_reason = self._check_relevance(query, result, tool_name)
                if not is_relevant:
                    issues.append(f"irrelevant: {relevance_reason}")
            
            # Process validation result
            if issues:
                validation_log.append({
                    "call_id": call_id,
                    "tool": tool_name,
                    "status": "failed",
                    "issues": issues,
                    "params": params
                })
                
                # Generate retry instruction
                retry_params = self._generate_retry_params(tool_name, params, issues, query)
                if retry_params:
                    retry_queue.append({
                        "id": f"{call_id}_retry",
                        "name": tool_name,
                        "params": retry_params,
                        "priority": 1,
                        "reason": issues[0],
                        "original_params": params,
                        "original_call_id": call_id
                    })
            else:
                validated_results[call_id] = result_data
                validation_log.append({
                    "call_id": call_id,
                    "tool": tool_name,
                    "status": "passed",
                    "params": params
                })
        
        return {
            "validated_results": validated_results,
            "retry_queue": retry_queue,
            "validation_log": validation_log,
            "timestamp": datetime.now().isoformat()
        }
    
    def _check_relevance(self, query: str, result: str, tool_name: str) -> tuple[bool, str]:
        """
        Use LLM to check if the result is relevant to the query.
        
        Args:
            query: Original user query
            result: Tool result to check
            tool_name: Name of the tool for context
            
        Returns:
            tuple: (is_relevant: bool, reason: str)
        """
        # Truncate result for efficiency
        result_preview = str(result)[:500]
        
        prompt = f"""You are a Quality Control system. Check if this tool result is relevant.

User Query: "{query}"
Tool Used: {tool_name}
Tool Result Preview: "{result_preview}"

Is this result RELEVANT and HELPFUL for answering the user's query?
Consider:
- Does it contain information the user asked for?
- Is it about the right topic (not unrelated content like video games when asking about real survival)?
- Does it provide actionable or useful information?

Reply with ONLY one of:
YES - if the result is relevant and helpful
NO: <brief reason> - if the result is irrelevant or unhelpful

Answer:"""

        try:
            response = self.llm.invoke(prompt).strip().upper()
            
            if response.startswith("YES"):
                return True, "Relevant"
            elif response.startswith("NO"):
                reason = response.replace("NO:", "").replace("NO", "").strip()
                return False, reason or "Deemed irrelevant by quality check"
            else:
                # Ambiguous response, assume OK
                return True, "Assumed relevant"
                
        except Exception as e:
            # On error, assume OK to avoid blocking
            return True, f"Check failed: {e}"
    
    def _generate_retry_params(self, tool_name: str, original_params: dict, 
                                issues: list, query: str) -> dict | None:
        """
        Generate corrected parameters for retry.
        
        Args:
            tool_name: Tool to retry
            original_params: Parameters that failed
            issues: List of validation issues
            query: Original user query
            
        Returns:
            dict: New parameters, or None if retry not possible
        """
        schema = self.tool_schemas.get(tool_name, {})
        
        # For search tools, try a more specific query
        if tool_name in ["search_wikihow", "search_wikipedia"]:
            original_query = original_params.get("query", "")
            
            # Add specificity based on issues
            if any("minecraft" in i.lower() or "video game" in i.lower() or "irrelevant" in i.lower() for i in issues):
                # Add "real world" or "survival" qualifiers
                new_query = f"real world survival {original_query}"
            elif any("too_short" in i or "missing_markers" in i for i in issues):
                # Try a broader query
                new_query = " ".join(query.split()[:6])  # First 6 words of original
            else:
                new_query = f"practical {original_query}"
            
            return {"query": new_query.strip()[:100]}
        
        # For location tools, try extracting location differently
        if tool_name in ["get_weather", "get_location_info", "get_daylight_info", "get_astronomy_info"]:
            # Try to extract location from query more carefully
            words = query.split()
            # Look for capitalized words that might be places
            potential_locations = [w for w in words if w[0].isupper() and len(w) > 2 
                                   and w.lower() not in ["i", "how", "what", "where", "when", "the"]]
            if potential_locations:
                return {"location": potential_locations[0]}
        
        # For calculate_resources, try to extract numbers more carefully
        if tool_name == "calculate_resources":
            import re
            numbers = re.findall(r'\d+', query)
            if len(numbers) >= 2:
                return {"people": numbers[0], "days": numbers[1]}
            elif len(numbers) == 1:
                return {"people": numbers[0], "days": "7"}  # Default to week
        
        # Can't generate retry params
        return None


# =============================================================================
# ORCHESTRATION PIPELINE
# =============================================================================
class OrchestrationPipeline:
    """
    Complete orchestration pipeline combining Orchestrator, Worker, and Guardrail.
    Includes conversation memory for multi-turn context awareness.
    """
    
    def __init__(self, llm, tools: dict, max_retries: int = 2, memory: ConversationMemory = None):
        """
        Initialize the complete pipeline.
        
        Args:
            llm: LangChain LLM instance
            tools: Dictionary of available tools
            max_retries: Maximum retry attempts per tool
            memory: ConversationMemory instance (or creates new one)
        """
        self.memory = memory or ConversationMemory()
        self.orchestrator = Orchestrator(llm, memory=self.memory)
        self.worker = Worker(tools)
        self.guardrail = Guardrail(llm)
        self.max_retries = max_retries
        self.execution_log = []
    
    def run(self, query: str) -> dict:
        """
        Run the complete orchestration pipeline.
        
        Args:
            query: User's natural language query
            
        Returns:
            dict: Complete execution result with all metadata
        """
        start_time = datetime.now()
        self.execution_log = []
        
        # Phase 1: Planning
        self._log("planning", "Starting orchestrator planning phase")
        plan = self.orchestrator.plan(query)
        self._log("planning", f"Plan created with {len(plan.get('tools', []))} tools", plan)

        strategy = plan.get("recommended_retrieval_strategy")
        rag_stats_before = get_rag_stats_snapshot()
        with rag_strategy_context(strategy):
            # Phase 2: Initial Execution
            self._log("execution", f"Executing initial tool plan (rag_strategy={strategy})")
            results = self.worker.execute(plan.get("tools", []))
            self._log("execution", f"Initial execution complete: {len(results)} results")
            
            # Phase 3: Validation + Retry Loop
            self._log("validation", "Starting validation phase")
            validated = self.guardrail.validate(query, results, plan)
            retry_count = 0
            
            while validated.get("retry_queue") and retry_count < self.max_retries:
                retry_count += 1
                self._log("retry", f"Retry attempt {retry_count} for {len(validated['retry_queue'])} tools")
                
                # Execute retries
                retry_results = self.worker.execute(validated["retry_queue"])
                
                # Merge with validated results
                all_results = {**validated["validated_results"]}
                for call_id, result_data in retry_results.items():
                    all_results[call_id] = result_data
                
                # Re-validate
                validated = self.guardrail.validate(query, all_results, plan)
            
            self._log("validation", f"Validation complete after {retry_count} retries")
        rag_stats_after = get_rag_stats_snapshot()
        rag_stats_delta = {
            k: rag_stats_after.get(k, 0) - rag_stats_before.get(k, 0)
            for k in set(rag_stats_after) | set(rag_stats_before)
        }
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Add query to memory (response will be added by app after synthesis)
        self.memory.add_message("user", query)
        
        return {
            "query": query,
            "plan": plan,
            "results": validated.get("validated_results", {}),
            "failed_validations": validated.get("validation_log", []),
            "retry_count": retry_count,
            "execution_time": execution_time,
            "execution_log": self.execution_log,
            "context": self.memory.get_context_summary(),
            "rag_strategy": strategy,
            "rag_stats_delta": rag_stats_delta,
            "timestamp": start_time.isoformat()
        }
    
    def add_response_to_memory(self, response: str):
        """Add assistant's response to conversation memory."""
        self.memory.add_message("assistant", response)
    
    def _log(self, phase: str, message: str, data: Any = None):
        """Add entry to execution log."""
        self.execution_log.append({
            "phase": phase,
            "message": message,
            "data": data,
            "timestamp": datetime.now().isoformat()
        })


# =============================================================================
# LOGGING UTILITIES
# =============================================================================
def log_orchestration_event(event: dict, log_dir: str = "logs"):
    """
    Log orchestration events to daily log file.
    
    Args:
        event: Event data to log
        log_dir: Directory for log files
    """
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = log_path / f"{today}.md"
    
    # Format log entry
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = f"\n### Orchestration Event - {timestamp}\n"
    
    if "query" in event:
        q = str(event["query"])
        entry += f"**Query:** {q[:120]}{'...' if len(q) > 120 else ''}\n"
    plan = event.get("plan", {}) or {}
    planned_tools = plan.get("tools", []) or []
    if planned_tools:
        tools_used = [t.get("name", "?") for t in planned_tools]
        entry += f"**Tools Planned:** {', '.join(tools_used)}\n"
        entry += f"**Planned Calls:** {len(planned_tools)}\n"
    results = event.get("results", {}) or {}
    if results:
        entry += f"**Executed Calls:** {len(results)}\n"
        # top 3 durations
        durations = []
        for call_id, data in results.items():
            durations.append((data.get("execution_time", 0), call_id, data.get("name", "?")))
        durations.sort(reverse=True)
        top = durations[:3]
        if top:
            entry += "**Slowest Calls:** " + ", ".join([f"{name}:{call_id}={secs:.2f}s" for secs, call_id, name in top]) + "\n"
    if event.get("rag_strategy"):
        entry += f"**RAG Strategy:** {event['rag_strategy']}\n"
    if event.get("rag_stats_delta"):
        d = event["rag_stats_delta"]
        # Only log if any non-zero deltas
        nonzero = {k: v for k, v in d.items() if v}
        if nonzero:
            # Keep concise: only key hit/miss deltas
            keys = ["hyde_docs_cache_hit", "hyde_docs_cache_miss", "hyde_avg_embed_cache_hit", "hyde_avg_embed_cache_miss"]
            slim = {k: nonzero.get(k, 0) for k in keys if nonzero.get(k, 0)}
            entry += f"**HyDE Cache Delta:** {slim}\n"
    if "retry_count" in event:
        entry += f"**Retries:** {event['retry_count']}\n"
    if "execution_time" in event:
        entry += f"**Execution Time:** {event['execution_time']:.2f}s\n"
    
    # Append to log file
    with open(log_file, "a") as f:
        f.write(entry)

