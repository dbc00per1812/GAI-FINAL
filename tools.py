"""
Human Knowledge Preserver - Tool Definitions

This module defines tool-calling functions for the survival knowledge chatbot:
1. search_wikihow - RAG search through WikiHow articles
2. search_wikipedia - External API for encyclopedic knowledge
3. get_weather - External API for weather conditions
4. get_location_info - External API for geolocation/terrain info
5. search_edible_plants - External API for plant nutritional and safety data
6. get_daylight_info - External API for sunrise/sunset and solar timing
7. get_astronomy_info - Moon phase calculation and celestial navigation data
"""

import requests
import copy
import time
from contextlib import contextmanager
from langchain_core.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

PERSIST_DIR = "vector_db"

# =============================================================================
# RAG CONFIGURATION - Advanced Retrieval Settings
# =============================================================================
RAG_CONFIG = {
    "use_hyde": True,
    "use_multi_query": False,  # Will enable in Phase 3
    "use_reranking": False,    # Will enable in Phase 4
    "num_hypothetical_docs": 3,
    "num_query_variations": 3,
    "retrieval_k": 10,  # Retrieve more initially, then rerank to top 4
    "hyde_temperature": 0.7,
    # Performance controls (used by orchestration/pipeline)
    "hyde_cache_ttl_seconds": 60 * 60 * 24,  # 24h
    "hyde_max_generation_seconds": 3.0,  # soft budget per HyDE call
}

# HyDE prompt template
HYDE_PROMPT = """You are a WikiHow expert writing a practical survival guide. Generate a realistic WikiHow article excerpt that would answer this question.
Write in WikiHow's instructional style with clear, actionable steps.

Question: {query}

WikiHow-style answer (write 2-3 paragraphs with specific steps and practical advice):"""

# Query expansion prompt template
QUERY_EXPANSION_PROMPT = """Rewrite this survival/knowledge question 3 different ways to search for the same information.
Keep the core intent but vary the wording and approach.

Original: {query}

Alternative versions:
1."""

# =============================================================================
# TOOL SCHEMAS - Registry for orchestration system
# =============================================================================
TOOL_SCHEMAS = {
    "search_wikihow": {
        "description": "Search WikiHow for practical how-to guides and step-by-step survival instructions",
        "required_params": ["query"],
        "optional_params": [],
        "param_types": {"query": "str"},
        "param_extraction": "search_terms",
        "validation": {
            "min_length": 50,
            "must_not_contain": ["minecraft", "video game", "fortnite", "roblox"],
            "relevance_check": True
        },
        "use_when": ["how to", "step-by-step", "practical skills", "diy", "survival techniques", "build", "make", "create"]
    },
    "search_wikipedia": {
        "description": "Search Wikipedia for encyclopedic knowledge, scientific explanations, and background context",
        "required_params": ["query"],
        "optional_params": [],
        "param_types": {"query": "str"},
        "param_extraction": "topic_extraction",
        "validation": {
            "min_length": 50,
            "relevance_check": True
        },
        "use_when": ["what is", "explain", "science", "history", "definition", "background", "why does"]
    },
    "get_weather": {
        "description": "Get current weather conditions and forecast for a specific location",
        "required_params": ["location"],
        "optional_params": [],
        "param_types": {"location": "str"},
        "param_extraction": "location_name",
        "validation": {
            "must_contain": ["°C", "°F", "temperature", "Weather for"],
            "min_length": 100
        },
        "use_when": ["weather", "temperature", "rain", "forecast", "climate", "conditions"]
    },
    "get_location_info": {
        "description": "Get geographical information about a location including coordinates, terrain, and nearby features",
        "required_params": ["location"],
        "optional_params": [],
        "param_types": {"location": "str"},
        "param_extraction": "location_name",
        "validation": {
            "must_contain": ["Coordinates", "lat", "lon"],
            "min_length": 50
        },
        "use_when": ["where is", "location", "coordinates", "geography", "terrain", "area", "region"]
    },
    "get_daylight_info": {
        "description": "Get sunrise, sunset, day length, and solar timing information for a location",
        "required_params": ["location"],
        "optional_params": [],
        "param_types": {"location": "str"},
        "param_extraction": "location_name",
        "validation": {
            "must_contain": ["sunrise", "sunset", "Sunrise", "Sunset"],
            "min_length": 100
        },
        "use_when": ["sunrise", "sunset", "daylight", "solar", "dawn", "dusk", "golden hour", "twilight"]
    },
    "get_astronomy_info": {
        "description": "Get astronomical information including moon phase, illumination, and celestial navigation data",
        "required_params": ["location"],
        "optional_params": [],
        "param_types": {"location": "str"},
        "param_extraction": "location_name",
        "validation": {
            "must_contain": ["moon", "Moon", "phase", "illumination"],
            "min_length": 100
        },
        "use_when": ["moon", "lunar", "stars", "celestial", "astronomy", "night sky", "phase"]
    },
    "search_edible_plants": {
        "description": "Search for information about edible plants including nutritional data, safety, and edibility",
        "required_params": ["plant_name"],
        "optional_params": [],
        "param_types": {"plant_name": "str"},
        "param_extraction": "plant_name_extraction",
        "validation": {
            "min_length": 30,
            "relevance_check": True
        },
        "use_when": ["edible", "plant", "forage", "berry", "mushroom", "herb", "eat", "safe to eat", "poisonous"]
    },
    "prioritize_survival_skills": {
        "description": "Analyze a survival scenario and prioritize skills/actions based on the Rule of 3s and urgency",
        "required_params": ["scenario"],
        "optional_params": [],
        "param_types": {"scenario": "str"},
        "param_extraction": "full_query",
        "validation": {
            "must_contain": ["Priority", "IMMEDIATE", "Rule of 3"],
            "min_length": 200
        },
        "use_when": ["prioritize", "emergency", "survival scenario", "stranded", "lost", "what first", "most important"]
    },
    "calculate_resources": {
        "description": "Calculate resource requirements (water, food, firewood) for survival scenarios",
        "required_params": ["people", "days"],
        "optional_params": ["resource_type", "activity_level", "season", "age_group"],
        "param_types": {
            "people": "str",
            "days": "str",
            "resource_type": "str",
            "activity_level": "str",
            "season": "str",
            "age_group": "str"
        },
        "param_extraction": "numeric_extraction",
        "validation": {
            "must_contain": ["Total", "Requirements", "per day"],
            "min_length": 100
        },
        "use_when": ["calculate", "how much", "how many", "resources", "supplies", "water for", "food for", "people", "days"]
    },
    "track_skill": {
        "description": "Track survival skills you're learning with proficiency levels and practice logs",
        "required_params": ["skill_name"],
        "optional_params": ["proficiency", "action"],
        "param_types": {
            "skill_name": "str",
            "proficiency": "str",
            "action": "str"
        },
        "param_extraction": "skill_extraction",
        "validation": {
            "min_length": 50
        },
        "use_when": ["track", "log", "skill", "learning", "progress", "practice", "my skills"]
    },
    "create_offline_guide": {
        "description": "Generate a compact, printable offline survival guide for essential topics",
        "required_params": ["topic"],
        "optional_params": [],
        "param_types": {"topic": "str"},
        "param_extraction": "topic_extraction",
        "valid_topics": ["water", "fire", "shelter", "food", "first_aid", "navigation", "overview", "all"],
        "validation": {
            "must_contain": ["OFFLINE SURVIVAL GUIDE", "📋"],
            "min_length": 500
        },
        "use_when": ["offline guide", "printable", "reference", "survival guide", "print", "pdf"]
    }
}

# Initialize embeddings once for reuse
_embeddings = None
_vectordb = None
_llm = None  # Will be set by HydeRetriever
_llm_hyde = None  # Optional fast LLM for HyDE doc generation

# HyDE in-memory caches (session lifetime)
_hyde_cache_docs: dict[str, dict] = {}
_hyde_cache_avg_embed: dict[str, dict] = {}

# Simple RAG stats for observability (session lifetime)
_rag_stats = {
    "hyde_docs_cache_hit": 0,
    "hyde_docs_cache_miss": 0,
    "hyde_avg_embed_cache_hit": 0,
    "hyde_avg_embed_cache_miss": 0,
}


def get_rag_stats_snapshot() -> dict:
    """Return a copy of current RAG stats (for per-request delta logging)."""
    return dict(_rag_stats)


@contextmanager
def rag_strategy_context(strategy: str | None):
    """
    Context manager that applies a retrieval strategy for the duration of a single request
    and restores previous settings afterward (prevents cross-turn bleed via global RAG_CONFIG).
    """
    snapshot = copy.deepcopy(RAG_CONFIG)
    try:
        if strategy == "standard":
            RAG_CONFIG["use_hyde"] = False
            RAG_CONFIG["use_multi_query"] = False
            RAG_CONFIG["use_reranking"] = False
            RAG_CONFIG["retrieval_k"] = 4
        elif strategy == "hyde_only":
            RAG_CONFIG["use_hyde"] = True
            RAG_CONFIG["use_multi_query"] = False
            RAG_CONFIG["use_reranking"] = False
            RAG_CONFIG["retrieval_k"] = 4
            # Keep HyDE fast by default; bump docs only when you explicitly want more quality
            RAG_CONFIG["num_hypothetical_docs"] = 1
        elif strategy == "multi_query_with_reranking":
            RAG_CONFIG["use_hyde"] = False
            RAG_CONFIG["use_multi_query"] = True
            RAG_CONFIG["use_reranking"] = True
            RAG_CONFIG["retrieval_k"] = 10
        elif strategy:
            # Default to hyde_only
            RAG_CONFIG["use_hyde"] = True
            RAG_CONFIG["use_multi_query"] = False
            RAG_CONFIG["use_reranking"] = False
            RAG_CONFIG["retrieval_k"] = 4
        yield
    finally:
        RAG_CONFIG.clear()
        RAG_CONFIG.update(snapshot)


def _hyde_cache_key(query: str, num_docs: int) -> str:
    """Create a stable cache key for HyDE based on query + settings."""
    import hashlib
    payload = f"v1|{num_docs}|{query}".encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def _get_vectordb():
    """Lazy load the vector database."""
    global _embeddings, _vectordb
    if _vectordb is None:
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        _vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=_embeddings)
    return _vectordb


def _get_embeddings():
    """Get the embeddings model (initializes vectordb if needed)."""
    _get_vectordb()  # This initializes _embeddings
    return _embeddings


# =============================================================================
# HYDE RETRIEVER - Hypothetical Document Embeddings
# =============================================================================
class HydeRetriever:
    """
    HyDE (Hypothetical Document Embeddings) Retriever.
    
    Improves retrieval by:
    1. Generating hypothetical answer documents from queries
    2. Embedding these hypothetical documents
    3. Using averaged embeddings for retrieval (better matches document style)
    """
    
    def __init__(self, vectordb, llm, num_hypothetical_docs=3):
        """
        Initialize HyDE retriever.
        
        Args:
            vectordb: ChromaDB vector store instance
            llm: LLM instance for generating hypothetical documents
            num_hypothetical_docs: Number of hypothetical documents to generate
        """
        self.vectordb = vectordb
        self.llm = llm
        self.num_hypothetical_docs = num_hypothetical_docs
        self.embeddings = _get_embeddings()
    
    def generate_hypothetical_docs(self, query: str) -> list[str]:
        """
        Generate hypothetical WikiHow-style documents that would answer the query.
        
        Args:
            query: User's question
            
        Returns:
            List of hypothetical document strings
        """
        # Cache by query + num docs
        key = _hyde_cache_key(query, self.num_hypothetical_docs)
        now = time.time()
        ttl = RAG_CONFIG.get("hyde_cache_ttl_seconds", 60 * 60 * 24)
        cached = _hyde_cache_docs.get(key)
        if cached and (now - cached.get("ts", 0)) < ttl:
            _rag_stats["hyde_docs_cache_hit"] += 1
            return cached.get("docs", [])
        _rag_stats["hyde_docs_cache_miss"] += 1

        hypothetical_docs = []
        
        start = time.time()
        max_s = float(RAG_CONFIG.get("hyde_max_generation_seconds", 3.0))

        for i in range(self.num_hypothetical_docs):
            if (time.time() - start) > max_s:
                break
            # Keep generation cheap; diversity comes mainly from prompt variation.
            prompt = HYDE_PROMPT.format(query=f"{query}\nVariation: {i+1}")
            
            try:
                # Generate hypothetical document
                response = self.llm.invoke(prompt)
                hypothetical_docs.append(response.strip())
            except Exception as e:
                # If generation fails, continue with what we have
                print(f"[HyDE] Failed to generate hypothetical doc {i+1}: {e}")
                continue
        
        _hyde_cache_docs[key] = {"ts": now, "docs": hypothetical_docs}
        return hypothetical_docs
    
    def embed_and_average(self, docs: list[str]):
        """
        Embed multiple documents and return their average embedding.
        
        Args:
            docs: List of document strings
            
        Returns:
            Averaged embedding vector (numpy array)
        """
        import numpy as np
        
        if not docs:
            return None

        # Cache averaged embedding for same query/doccount when docs came from cache
        # (keyed on concatenated docs hash)
        import hashlib
        docs_fingerprint = hashlib.md5("\n".join(docs).encode("utf-8")).hexdigest()
        cached = _hyde_cache_avg_embed.get(docs_fingerprint)
        now = time.time()
        ttl = RAG_CONFIG.get("hyde_cache_ttl_seconds", 60 * 60 * 24)
        if cached and (now - cached.get("ts", 0)) < ttl:
            _rag_stats["hyde_avg_embed_cache_hit"] += 1
            return cached.get("avg")
        _rag_stats["hyde_avg_embed_cache_miss"] += 1
        
        # Embed each hypothetical document
        embeddings_list = []
        for doc in docs:
            try:
                # Use the same embedding model as the vector store
                embedding = self.embeddings.embed_query(doc)
                embeddings_list.append(embedding)
            except Exception as e:
                print(f"[HyDE] Failed to embed document: {e}")
                continue
        
        if not embeddings_list:
            return None
        
        # Average the embeddings
        stacked = np.array(embeddings_list)
        averaged = np.mean(stacked, axis=0)
        _hyde_cache_avg_embed[docs_fingerprint] = {"ts": now, "avg": averaged}
        return averaged
    
    def retrieve_with_hyde(self, query: str, k: int = 4):
        """
        Retrieve documents using HyDE approach.
        
        Args:
            query: User's question
            k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents
        """
        # Generate hypothetical documents
        hypothetical_docs = self.generate_hypothetical_docs(query)
        
        if not hypothetical_docs:
            # Fallback to regular retrieval if HyDE fails
            print("[HyDE] No hypothetical docs generated, falling back to regular retrieval")
            retriever = self.vectordb.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)
        
        # Embed and average
        avg_embedding = self.embed_and_average(hypothetical_docs)
        
        if avg_embedding is None:
            # Fallback to regular retrieval if embedding fails
            print("[HyDE] Embedding failed, falling back to regular retrieval")
            retriever = self.vectordb.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)
        
        # Retrieve using the averaged embedding
        try:
            # Use similarity_search_by_vector for direct embedding search
            docs = self.vectordb.similarity_search_by_vector(
                embedding=avg_embedding.tolist(),
                k=k
            )
            return docs
        except Exception as e:
            print(f"[HyDE] Retrieval failed: {e}, falling back to regular retrieval")
            retriever = self.vectordb.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)


# =============================================================================
# MULTI-QUERY EXPANDER - Query Rewriting for Diverse Retrieval
# =============================================================================
class MultiQueryExpander:
    """
    Multi-Query Expansion for improved retrieval coverage.
    
    Generates multiple variations of a query to retrieve diverse relevant documents.
    """
    
    def __init__(self, llm, num_variations=3):
        """
        Initialize multi-query expander.
        
        Args:
            llm: LLM instance for query expansion
            num_variations: Number of query variations to generate
        """
        self.llm = llm
        self.num_variations = num_variations
    
    def expand_query(self, query: str) -> list[str]:
        """
        Generate multiple variations of the query.
        
        Args:
            query: Original user query
            
        Returns:
            List of query variations (including original)
        """
        prompt = QUERY_EXPANSION_PROMPT.format(query=query)
        
        try:
            response = self.llm.invoke(prompt)
            
            # Parse the variations from the response
            variations = [query]  # Always include original
            
            # Extract numbered variations
            lines = response.strip().split('\n')
            for line in lines:
                line = line.strip()
                # Look for numbered items (1., 2., 3., etc.)
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Remove numbering/bullets
                    clean_line = line.lstrip('0123456789.-) ').strip()
                    if clean_line and len(clean_line) > 10:  # Minimum query length
                        variations.append(clean_line)
            
            # Ensure we have enough variations
            while len(variations) < self.num_variations + 1:
                variations.append(query)  # Duplicate original if needed
            
            return variations[:self.num_variations + 1]
            
        except Exception as e:
            print(f"[MultiQuery] Failed to expand query: {e}")
            # Fallback: return just the original query
            return [query]
    
    def retrieve_with_multi_query(self, vectordb, query: str, k: int = 4):
        """
        Retrieve documents using multiple query variations.
        
        Args:
            vectordb: ChromaDB vector store
            query: Original user query
            k: Number of documents to retrieve per query
            
        Returns:
            Deduplicated list of retrieved documents
        """
        # Generate query variations
        query_variations = self.expand_query(query)
        
        # Retrieve documents for each variation
        all_docs = []
        seen_contents = set()
        
        for var_query in query_variations:
            try:
                retriever = vectordb.as_retriever(search_kwargs={"k": k})
                docs = retriever.invoke(var_query)
                
                # Deduplicate based on content
                for doc in docs:
                    content = doc.page_content.strip()
                    content_hash = hash(content[:200])  # Hash first 200 chars
                    
                    if content_hash not in seen_contents:
                        seen_contents.add(content_hash)
                        all_docs.append(doc)
                        
            except Exception as e:
                print(f"[MultiQuery] Failed to retrieve for variation '{var_query[:50]}': {e}")
                continue
        
        # Return top k documents
        return all_docs[:k]


# =============================================================================
# RESULT RERANKER - LLM-based Relevance Scoring
# =============================================================================
def rerank_results(query: str, documents: list, llm, top_k: int = 4):
    """
    Rerank retrieved documents using LLM-based relevance scoring.
    
    Args:
        query: Original user query
        documents: List of retrieved documents
        llm: LLM instance for scoring
        top_k: Number of top documents to return
        
    Returns:
        Reranked list of top documents
    """
    if not documents or len(documents) <= top_k:
        return documents
    
    # Score each document
    scored_docs = []
    
    for i, doc in enumerate(documents):
        content_preview = doc.page_content[:300]  # First 300 chars
        
        # Prompt LLM to score relevance
        score_prompt = f"""Rate how relevant this WikiHow excerpt is to the user's question.
Score from 0-10 where:
- 0-3: Not relevant or off-topic
- 4-6: Somewhat relevant, partial match
- 7-9: Highly relevant, directly answers question
- 10: Perfect match, exactly what user needs

Question: {query}

WikiHow Excerpt:
{content_preview}

Reply with ONLY a number from 0-10:"""
        
        try:
            response = llm.invoke(score_prompt).strip()
            # Extract first number from response
            import re
            numbers = re.findall(r'\d+', response)
            score = int(numbers[0]) if numbers else 5  # Default to middle score
            score = min(10, max(0, score))  # Clamp to 0-10
        except Exception as e:
            print(f"[Reranker] Failed to score document {i}: {e}")
            score = 5  # Default middle score
        
        scored_docs.append((score, doc))
    
    # Sort by score (descending) and return top k
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    reranked = [doc for score, doc in scored_docs[:top_k]]
    
    return reranked


def deduplicate_documents(documents: list, similarity_threshold: float = 0.9) -> list:
    """
    Remove near-duplicate documents from retrieval results.
    
    Args:
        documents: List of documents to deduplicate
        similarity_threshold: Threshold for considering documents duplicates (0-1)
        
    Returns:
        Deduplicated list of documents
    """
    if not documents:
        return documents
    
    unique_docs = []
    seen_hashes = set()
    
    for doc in documents:
        content = doc.page_content.strip()
        
        # Simple hash-based deduplication (first 200 chars)
        content_hash = hash(content[:200])
        
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            unique_docs.append(doc)
    
    return unique_docs


@tool
def search_wikihow(query: str) -> str:
    """
    Search the WikiHow knowledge base for practical how-to guides and step-by-step instructions.
    
    Advanced retrieval pipeline with:
    - HyDE (Hypothetical Document Embeddings) for better semantic matching
    - Multi-query expansion for diverse results
    - LLM-based reranking for relevance optimization
    
    Use this tool when the user asks about:
    - How to do something practical (cooking, building, repairing, crafting)
    - Step-by-step instructions for tasks
    - Life skills and survival techniques
    - DIY projects and practical knowledge
    
    Args:
        query: The search query describing what the user wants to learn how to do
        
    Returns:
        Relevant excerpts from WikiHow articles with practical instructions
    """
    try:
        vectordb = _get_vectordb()
        
        # Determine retrieval strategy based on config
        use_hyde = RAG_CONFIG["use_hyde"] and _llm is not None
        use_multi_query = RAG_CONFIG["use_multi_query"] and _llm is not None
        use_reranking = RAG_CONFIG["use_reranking"] and _llm is not None
        
        # Retrieve more documents initially if reranking
        initial_k = RAG_CONFIG["retrieval_k"] if use_reranking else 4
        
        # Step 1: Retrieval
        if use_hyde:
            # Use HyDE retrieval
            hyde_retriever = HydeRetriever(
                vectordb=vectordb,
                llm=_llm_hyde or _llm,
                num_hypothetical_docs=RAG_CONFIG["num_hypothetical_docs"]
            )
            docs = hyde_retriever.retrieve_with_hyde(query, k=initial_k)
        elif use_multi_query:
            # Use multi-query expansion
            multi_query_expander = MultiQueryExpander(
                llm=_llm,
                num_variations=RAG_CONFIG["num_query_variations"]
            )
            docs = multi_query_expander.retrieve_with_multi_query(vectordb, query, k=initial_k)
        else:
            # Fallback to regular retrieval
            retriever = vectordb.as_retriever(search_kwargs={"k": initial_k})
            docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant WikiHow articles found for this query."
        
        # Step 2: Deduplicate
        docs = deduplicate_documents(docs)
        
        # Step 3: Rerank if enabled
        if use_reranking and len(docs) > 4:
            docs = rerank_results(query, docs, _llm, top_k=4)
        else:
            docs = docs[:4]  # Take top 4
        
        # Step 4: Format results
        results = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content.strip()
            results.append(f"**WikiHow Source {i}:**\n{content}")
        
        return "\n\n---\n\n".join(results)
    except Exception as e:
        return f"Error searching WikiHow: {str(e)}"


def set_llm_for_hyde(llm):
    """
    Set the LLM instance to be used by HyDE retriever.
    Should be called once at application startup.
    
    Args:
        llm: LangChain LLM instance (e.g., Ollama)
    """
    global _llm
    _llm = llm


def set_llm_for_hyde_generation(llm):
    """
    Set a (preferably fast) LLM specifically for HyDE hypothetical doc generation.
    If unset, HyDE falls back to the general RAG LLM.
    """
    global _llm_hyde
    _llm_hyde = llm


def configure_rag_strategy(strategy: str):
    """
    Configure RAG retrieval strategy based on orchestrator's complexity analysis.
    
    Strategies:
    - 'standard': Basic similarity search (fastest, lowest complexity)
    - 'hyde_only': HyDE retrieval (medium complexity, better semantic matching)
    - 'multi_query_with_reranking': Full pipeline (high complexity, best results)
    
    Args:
        strategy: Retrieval strategy name
    """
    global RAG_CONFIG
    
    if strategy == "standard":
        RAG_CONFIG["use_hyde"] = False
        RAG_CONFIG["use_multi_query"] = False
        RAG_CONFIG["use_reranking"] = False
        RAG_CONFIG["retrieval_k"] = 4
    elif strategy == "hyde_only":
        RAG_CONFIG["use_hyde"] = True
        RAG_CONFIG["use_multi_query"] = False
        RAG_CONFIG["use_reranking"] = False
        RAG_CONFIG["retrieval_k"] = 4
    elif strategy == "multi_query_with_reranking":
        RAG_CONFIG["use_hyde"] = False  # Use multi-query instead
        RAG_CONFIG["use_multi_query"] = True
        RAG_CONFIG["use_reranking"] = True
        RAG_CONFIG["retrieval_k"] = 10
    else:
        # Default to hyde_only
        RAG_CONFIG["use_hyde"] = True
        RAG_CONFIG["use_multi_query"] = False
        RAG_CONFIG["use_reranking"] = False
        RAG_CONFIG["retrieval_k"] = 4


@tool
def search_wikipedia(query: str) -> str:
    """
    Search Wikipedia for encyclopedic knowledge, scientific information, and background context.
    
    Use this tool when the user needs:
    - Scientific explanations (why something works, chemistry, biology, physics)
    - Historical context or background information
    - Definitions and encyclopedic knowledge
    - Information about plants, animals, materials, or natural phenomena
    
    Args:
        query: The topic or concept to look up on Wikipedia
        
    Returns:
        A summary of the Wikipedia article on the topic
    """
    try:
        # Use Wikipedia's API directly (no API key needed)
        url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 404:
            # Try search API if direct page not found
            search_url = "https://en.wikipedia.org/w/api.php"
            search_params = {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": 3
            }
            search_response = requests.get(search_url, params=search_params, headers=headers, timeout=10)
            search_data = search_response.json()
            
            if search_data.get("query", {}).get("search"):
                # Get the first result
                first_result = search_data["query"]["search"][0]
                title = first_result["title"]
                # Fetch that page
                url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + title.replace(" ", "_")
                response = requests.get(url, headers=headers, timeout=10)
            else:
                return f"No Wikipedia articles found for '{query}'."
        
        if response.status_code == 200:
            data = response.json()
            title = data.get("title", "Unknown")
            extract = data.get("extract", "No summary available.")
            return f"**Wikipedia: {title}**\n\n{extract}"
        else:
            return f"Could not retrieve Wikipedia information for '{query}'."
            
    except requests.exceptions.Timeout:
        return "Wikipedia request timed out. Please try again."
    except Exception as e:
        return f"Error searching Wikipedia: {str(e)}"


@tool
def get_weather(location: str) -> str:
    """
    Get current weather conditions and forecast for a location.
    
    Use this tool when the user needs:
    - Current weather conditions for planning outdoor activities
    - Weather forecast for agriculture/planting decisions
    - Temperature, precipitation, wind information
    - Weather safety information for travel or shelter planning
    
    Args:
        location: The city, town, or location name to get weather for
        
    Returns:
        Current weather conditions and short-term forecast
    """
    try:
        # Use wttr.in - completely free, no API key needed
        url = f"https://wttr.in/{location}?format=j1"
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            # Extract current conditions
            current = data.get("current_condition", [{}])[0]
            temp_c = current.get("temp_C", "N/A")
            temp_f = current.get("temp_F", "N/A")
            feels_like_c = current.get("FeelsLikeC", "N/A")
            humidity = current.get("humidity", "N/A")
            weather_desc = current.get("weatherDesc", [{}])[0].get("value", "Unknown")
            wind_speed = current.get("windspeedKmph", "N/A")
            wind_dir = current.get("winddir16Point", "N/A")
            precip_mm = current.get("precipMM", "0")
            
            # Extract location info
            nearest = data.get("nearest_area", [{}])[0]
            area_name = nearest.get("areaName", [{}])[0].get("value", location)
            country = nearest.get("country", [{}])[0].get("value", "")
            
            result = f"""**Weather for {area_name}, {country}**

**Current Conditions:**
- Temperature: {temp_c}°C ({temp_f}°F)
- Feels Like: {feels_like_c}°C
- Conditions: {weather_desc}
- Humidity: {humidity}%
- Wind: {wind_speed} km/h from {wind_dir}
- Precipitation: {precip_mm} mm
"""
            
            # Add 3-day forecast
            forecast = data.get("weather", [])
            if forecast:
                result += "\n**3-Day Forecast:**\n"
                for day in forecast[:3]:
                    date = day.get("date", "")
                    max_temp = day.get("maxtempC", "N/A")
                    min_temp = day.get("mintempC", "N/A")
                    desc = day.get("hourly", [{}])[4].get("weatherDesc", [{}])[0].get("value", "")
                    chance_rain = day.get("hourly", [{}])[4].get("chanceofrain", "0")
                    result += f"- {date}: {min_temp}°C to {max_temp}°C, {desc}, {chance_rain}% chance of rain\n"
            
            return result
        else:
            return f"Could not retrieve weather for '{location}'. Please check the location name."
            
    except requests.exceptions.Timeout:
        return "Weather request timed out. Please try again."
    except Exception as e:
        return f"Error getting weather: {str(e)}"


@tool
def get_location_info(location: str) -> str:
    """
    Get geographical information about a location including coordinates, terrain, and nearby features.
    
    Use this tool when the user needs:
    - Coordinates of a location for navigation
    - Information about terrain, elevation, or geography
    - To find nearby water sources, forests, or resources
    - To understand the landscape of an area for settlement planning
    
    Args:
        location: The place name, address, or feature to look up
        
    Returns:
        Geographical information including coordinates and location details
    """
    try:
        # Use Nominatim (OpenStreetMap) - free, no API key needed
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": location,
            "format": "json",
            "limit": 3,
            "addressdetails": 1,
            "extratags": 1
        }
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            if not data:
                return f"No geographical information found for '{location}'."
            
            results = []
            for place in data[:3]:
                name = place.get("display_name", "Unknown")
                lat = place.get("lat", "N/A")
                lon = place.get("lon", "N/A")
                place_type = place.get("type", "unknown")
                category = place.get("class", "unknown")
                importance = place.get("importance", 0)
                
                # Get address details
                address = place.get("address", {})
                country = address.get("country", "")
                state = address.get("state", "")
                
                # Get extra tags if available
                extra = place.get("extratags", {})
                population = extra.get("population", "Unknown")
                
                result = f"""**{name}**
- Coordinates: {lat}, {lon}
- Type: {category}/{place_type}
- Country: {country}
- Region/State: {state}
- Population: {population}
"""
                results.append(result)
            
            # Also search for nearby water features
            water_url = "https://nominatim.openstreetmap.org/search"
            water_params = {
                "q": f"river near {location}",
                "format": "json",
                "limit": 2
            }
            water_response = requests.get(water_url, params=water_params, headers=headers, timeout=5)
            
            if water_response.status_code == 200:
                water_data = water_response.json()
                if water_data:
                    results.append("\n**Nearby Water Sources:**")
                    for water in water_data[:2]:
                        water_name = water.get("display_name", "Unknown water source")
                        results.append(f"- {water_name}")
            
            return "\n".join(results)
        else:
            return f"Could not retrieve location information for '{location}'."
            
    except requests.exceptions.Timeout:
        return "Location request timed out. Please try again."
    except Exception as e:
        return f"Error getting location info: {str(e)}"


@tool
def search_edible_plants(plant_name: str) -> str:
    """
    Search for information about edible plants including nutritional data, safety, and edibility.
    
    Use this tool when the user needs:
    - Information about whether a plant is safe to eat
    - Nutritional content of edible plants
    - Foraging safety and identification help
    - Details about wild or cultivated edible plants
    
    Args:
        plant_name: The name of the plant to search for
        
    Returns:
        Nutritional information, ingredients, and safety data about the plant
    """
    try:
        # First, try Open Food Facts API (completely free, no key needed)
        search_url = "https://world.openfoodfacts.org/cgi/search.pl"
        params = {
            "search_terms": plant_name,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": 3
        }
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        response = requests.get(search_url, params=params, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            products = data.get("products", [])
            
            if products:
                results = [f"**Edible Plant Information: {plant_name}**\n"]
                
                for i, product in enumerate(products[:2], 1):
                    product_name = product.get("product_name", "Unknown")
                    brands = product.get("brands", "Generic")
                    
                    # Get nutritional data
                    nutriments = product.get("nutriments", {})
                    energy = nutriments.get("energy-kcal_100g", "N/A")
                    proteins = nutriments.get("proteins_100g", "N/A")
                    carbs = nutriments.get("carbohydrates_100g", "N/A")
                    fat = nutriments.get("fat_100g", "N/A")
                    fiber = nutriments.get("fiber_100g", "N/A")
                    
                    # Get ingredients if available
                    ingredients = product.get("ingredients_text", "Not available")
                    if len(ingredients) > 200:
                        ingredients = ingredients[:200] + "..."
                    
                    # Get categories
                    categories = product.get("categories", "Unknown")
                    
                    result = f"""
**Source {i}: {product_name}** ({brands})
- Categories: {categories}

**Nutritional Information (per 100g):**
- Energy: {energy} kcal
- Proteins: {proteins}g
- Carbohydrates: {carbs}g
- Fat: {fat}g
- Fiber: {fiber}g

**Ingredients/Composition:**
{ingredients}
"""
                    results.append(result)
                
                # Add safety note
                results.append("""
**⚠️ Safety Note:** 
This data is from food product databases. For wild plant foraging:
- Always verify plant identification with multiple reliable sources
- Never eat a plant unless you are 100% certain of its identification
- Some plants have toxic lookalikes
- Consider consulting a local foraging expert or field guide
""")
                
                return "\n".join(results)
        
        # If Open Food Facts has no results, fall back to Wikipedia
        wikipedia_result = search_wikipedia(f"{plant_name} edible plant")
        
        if "No Wikipedia articles found" in wikipedia_result:
            return f"""No specific food database entries found for '{plant_name}'.

**Foraging Safety Reminder:**
- Only consume plants you can identify with 100% certainty
- Use multiple field guides and expert resources
- Be aware of toxic lookalikes
- Start with small amounts when trying new wild foods
- Consider taking a foraging course with a local expert

Try searching for the specific plant name or its scientific name for more detailed information."""
        else:
            return f"""**Open Food Facts database has limited entries for '{plant_name}'.**

Falling back to encyclopedic information:

{wikipedia_result}

**Foraging Safety Reminder:**
- Always verify wild plant identification with multiple reliable sources
- Never consume a plant unless absolutely certain of its identity
- Some edible plants have toxic parts or lookalikes
- Consult local foraging experts or comprehensive field guides
"""
            
    except requests.exceptions.Timeout:
        return "Request timed out. Please try again."
    except Exception as e:
        return f"Error searching for plant information: {str(e)}"


@tool
def get_daylight_info(location: str) -> str:
    """
    Get sunrise, sunset, day length, and solar timing information for a location.
    
    Use this tool when the user needs:
    - Sunrise and sunset times for planning activities
    - Day length for agriculture or solar energy planning
    - Solar noon timing for optimal sun positioning
    - Golden hour times for photography or light-dependent tasks
    - Twilight times for navigation and activity scheduling
    
    Args:
        location: The place name or city to get daylight information for
        
    Returns:
        Detailed sunrise/sunset times, day length, solar noon, and twilight information
    """
    try:
        # Step 1: Get coordinates using Nominatim
        nominatim_url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": location,
            "format": "json",
            "limit": 1
        }
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        geo_response = requests.get(nominatim_url, params=params, headers=headers, timeout=10)
        
        if geo_response.status_code != 200:
            return f"Could not find coordinates for '{location}'."
        
        geo_data = geo_response.json()
        if not geo_data:
            return f"Location '{location}' not found. Please check the spelling or try a nearby city."
        
        # Extract coordinates and location name
        lat = geo_data[0].get("lat")
        lon = geo_data[0].get("lon")
        display_name = geo_data[0].get("display_name", location)
        
        # Step 2: Query Sunrise-Sunset API
        sunrise_url = "https://api.sunrise-sunset.org/json"
        sun_params = {
            "lat": lat,
            "lng": lon,
            "formatted": 0  # Get ISO 8601 format for easier parsing
        }
        
        sun_response = requests.get(sunrise_url, params=sun_params, timeout=10)
        
        if sun_response.status_code != 200:
            return f"Could not retrieve daylight information for coordinates {lat}, {lon}."
        
        sun_data = sun_response.json()
        
        if sun_data.get("status") != "OK":
            return f"Error retrieving daylight data: {sun_data.get('status', 'Unknown error')}"
        
        results = sun_data.get("results", {})
        
        # Extract times (they come in UTC ISO format)
        from datetime import datetime
        
        def format_time(iso_string):
            """Convert ISO 8601 UTC time to readable format."""
            try:
                dt = datetime.fromisoformat(iso_string.replace("Z", "+00:00"))
                return dt.strftime("%H:%M UTC")
            except:
                return iso_string
        
        sunrise = format_time(results.get("sunrise", "N/A"))
        sunset = format_time(results.get("sunset", "N/A"))
        solar_noon = format_time(results.get("solar_noon", "N/A"))
        day_length = results.get("day_length", "N/A")
        
        # Convert day_length from seconds to hours and minutes
        if isinstance(day_length, int):
            hours = day_length // 3600
            minutes = (day_length % 3600) // 60
            day_length_str = f"{hours}h {minutes}m"
        else:
            day_length_str = str(day_length)
        
        # Twilight times
        civil_twilight_begin = format_time(results.get("civil_twilight_begin", "N/A"))
        civil_twilight_end = format_time(results.get("civil_twilight_end", "N/A"))
        nautical_twilight_begin = format_time(results.get("nautical_twilight_begin", "N/A"))
        nautical_twilight_end = format_time(results.get("nautical_twilight_end", "N/A"))
        astronomical_twilight_begin = format_time(results.get("astronomical_twilight_begin", "N/A"))
        astronomical_twilight_end = format_time(results.get("astronomical_twilight_end", "N/A"))
        
        # Golden hour (approximate: ~1 hour before sunset and after sunrise)
        result = f"""**Daylight Information for {display_name}**

**Coordinates:** {lat}, {lon}

**Solar Times (UTC - adjust for your timezone):**
- Sunrise: {sunrise}
- Sunset: {sunset}
- Solar Noon: {solar_noon}
- Day Length: {day_length_str}

**Twilight Times:**
- Civil Twilight: {civil_twilight_begin} to {civil_twilight_end}
  (Enough light for outdoor activities without artificial light)
- Nautical Twilight: {nautical_twilight_begin} to {nautical_twilight_end}
  (Horizon visible, suitable for celestial navigation)
- Astronomical Twilight: {astronomical_twilight_begin} to {astronomical_twilight_end}
  (Sky dark enough for astronomical observations)

**Practical Applications:**
- **Agriculture**: Best planting/harvesting during daylight hours
- **Solar Energy**: Peak generation around solar noon
- **Photography**: Golden hour ~1 hour after sunrise and before sunset
- **Outdoor Activities**: Plan between civil twilight times for natural light
- **Navigation**: Use nautical twilight for star navigation with visible horizon
- **Astronomy**: Best stargazing after astronomical twilight ends

**Note:** All times are in UTC. Convert to your local timezone for accuracy.
"""
        
        return result
        
    except requests.exceptions.Timeout:
        return "Daylight information request timed out. Please try again."
    except Exception as e:
        return f"Error getting daylight information: {str(e)}"


@tool
def get_astronomy_info(location: str) -> str:
    """
    Get astronomical information including moon phase, illumination, and celestial navigation data.
    
    Use this tool when the user needs:
    - Current moon phase and illumination for night activities
    - Moonrise and moonset times for planning
    - Astronomical information for navigation without GPS
    - Night sky conditions for visibility planning
    - Calendar tracking using lunar cycles
    
    Args:
        location: The place name or city to get astronomy information for
        
    Returns:
        Moon phase, illumination percentage, twilight times, and navigation guidance
    """
    try:
        # Step 1: Get coordinates using Nominatim
        nominatim_url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": location,
            "format": "json",
            "limit": 1
        }
        headers = {
            "User-Agent": "HumanKnowledgePreserver/1.0 (Educational Project)"
        }
        
        geo_response = requests.get(nominatim_url, params=params, headers=headers, timeout=10)
        
        if geo_response.status_code != 200:
            return f"Could not find coordinates for '{location}'."
        
        geo_data = geo_response.json()
        if not geo_data:
            return f"Location '{location}' not found. Please check the spelling or try a nearby city."
        
        # Extract coordinates and location name
        lat = float(geo_data[0].get("lat"))
        lon = float(geo_data[0].get("lon"))
        display_name = geo_data[0].get("display_name", location)
        
        # Step 2: Calculate moon phase using astronomical algorithm
        from datetime import datetime, timezone
        import math
        
        now = datetime.now(timezone.utc)
        
        def calculate_moon_phase(date):
            """
            Calculate moon phase using astronomical algorithm.
            Returns: phase name, illumination %, and phase angle
            
            Algorithm based on simplified lunar phase calculation.
            """
            # Known new moon reference: January 6, 2000, 18:14 UTC
            new_moon_reference = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)
            
            # Lunar cycle is approximately 29.53059 days
            lunar_cycle = 29.53059
            
            # Calculate days since reference new moon
            delta = date - new_moon_reference
            days_since_new = delta.total_seconds() / 86400.0
            
            # Calculate current position in lunar cycle
            cycles = days_since_new / lunar_cycle
            phase_position = (cycles - int(cycles)) * lunar_cycle
            
            # Calculate illumination (0-100%)
            phase_angle = (phase_position / lunar_cycle) * 360
            illumination = (1 - math.cos(math.radians(phase_angle))) / 2 * 100
            
            # Determine phase name
            if phase_position < 1.84566:
                phase_name = "New Moon"
                emoji = "🌑"
            elif phase_position < 7.38264:
                phase_name = "Waxing Crescent"
                emoji = "🌒"
            elif phase_position < 9.22830:
                phase_name = "First Quarter"
                emoji = "🌓"
            elif phase_position < 14.76528:
                phase_name = "Waxing Gibbous"
                emoji = "🌔"
            elif phase_position < 16.61094:
                phase_name = "Full Moon"
                emoji = "🌕"
            elif phase_position < 22.14792:
                phase_name = "Waning Gibbous"
                emoji = "🌖"
            elif phase_position < 23.99358:
                phase_name = "Last Quarter"
                emoji = "🌗"
            else:
                phase_name = "Waning Crescent"
                emoji = "🌘"
            
            # Calculate days until next full and new moon
            if phase_position < 14.76528:
                days_to_full = 14.76528 - phase_position
            else:
                days_to_full = (lunar_cycle - phase_position) + 14.76528
            
            if phase_position < lunar_cycle / 2:
                days_to_new = lunar_cycle - phase_position
            else:
                days_to_new = lunar_cycle - phase_position
            
            return {
                "name": phase_name,
                "emoji": emoji,
                "illumination": round(illumination, 1),
                "phase_angle": round(phase_angle, 1),
                "days_to_full": round(days_to_full, 1),
                "age": round(phase_position, 1)
            }
        
        moon = calculate_moon_phase(now)
        
        # Step 3: Get twilight times from sunrise-sunset API
        sunrise_url = "https://api.sunrise-sunset.org/json"
        sun_params = {
            "lat": lat,
            "lng": lon,
            "formatted": 0
        }
        
        sun_response = requests.get(sunrise_url, params=sun_params, timeout=10)
        
        def format_time(iso_string):
            """Convert ISO 8601 UTC time to readable format."""
            try:
                dt = datetime.fromisoformat(iso_string.replace("Z", "+00:00"))
                return dt.strftime("%H:%M UTC")
            except:
                return iso_string
        
        twilight_info = ""
        if sun_response.status_code == 200:
            sun_data = sun_response.json()
            if sun_data.get("status") == "OK":
                results = sun_data.get("results", {})
                
                astronomical_begin = format_time(results.get("astronomical_twilight_begin", "N/A"))
                astronomical_end = format_time(results.get("astronomical_twilight_end", "N/A"))
                nautical_begin = format_time(results.get("nautical_twilight_begin", "N/A"))
                nautical_end = format_time(results.get("nautical_twilight_end", "N/A"))
                
                twilight_info = f"""
**Twilight Times (UTC):**
- Astronomical Twilight: {astronomical_begin} to {astronomical_end}
  (Complete darkness for stargazing after evening twilight)
- Nautical Twilight: {nautical_begin} to {nautical_end}
  (Horizon visible for celestial navigation)
"""
        
        # Build comprehensive astronomy report
        result = f"""**Astronomical Information for {display_name}**

**Coordinates:** {lat}°, {lon}°

**Moon Phase Information:**
{moon['emoji']} **{moon['name']}**
- Illumination: {moon['illumination']}%
- Lunar Age: {moon['age']} days into cycle
- Phase Angle: {moon['phase_angle']}°
- Days to Full Moon: ~{moon['days_to_full']} days

{twilight_info}
**Celestial Navigation Tips:**
- **Best Stargazing:** After astronomical twilight ends, when sky is darkest
- **Moon Navigation:** Current illumination of {moon['illumination']}% provides {'excellent' if moon['illumination'] > 75 else 'good' if moon['illumination'] > 40 else 'minimal'} natural night light
- **Star Visibility:** {'Reduced due to bright moon' if moon['illumination'] > 75 else 'Good conditions' if moon['illumination'] < 40 else 'Fair conditions'}
- **Navigation Stars:** Look for Polaris (North Star) in Northern Hemisphere for direction
- **Southern Cross:** Use Crux constellation in Southern Hemisphere for south direction

**Lunar Calendar Applications:**
- **Full Moon** ({moon['days_to_full']} days away): Best for night activities, fishing, harvesting
- **New Moon**: Ideal for stargazing and astronomy
- **Waxing Moon** (growing): Traditional time for planting above-ground crops
- **Waning Moon** (shrinking): Traditional time for pruning and root crops

**Moon Phase Meanings:**
- New Moon (🌑): Beginning of cycle, dark sky, best for astronomy
- Waxing Crescent (🌒): Growing light, evening visibility
- First Quarter (🌓): Half illuminated, visible afternoon/evening
- Waxing Gibbous (🌔): Nearly full, bright night light
- Full Moon (🌕): Maximum illumination, all-night visibility
- Waning Gibbous (🌖): Still bright, rises after sunset
- Last Quarter (🌗): Half illuminated, visible late night/morning
- Waning Crescent (🌘): Minimal light, morning visibility

**Night Vision Preservation:**
- Allow 20-30 minutes for eyes to fully adapt to darkness
- Avoid bright lights (use red light to preserve night vision)
- Current moon brightness may {'significantly ' if moon['illumination'] > 75 else ''}impact night vision adaptation

**Note:** Times are in UTC. Convert to your local timezone. Moon calculations are approximate (+/- 1 day).
"""
        
        return result
        
    except requests.exceptions.Timeout:
        return "Astronomy information request timed out. Please try again."
    except Exception as e:
        return f"Error getting astronomy information: {str(e)}"


@tool
def prioritize_survival_skills(scenario: str) -> str:
    """
    Analyze a survival scenario and prioritize skills/actions based on the "Rule of 3s" and urgency.
    
    Use this tool when the user needs:
    - Help prioritizing actions in an emergency or survival situation
    - Understanding what to do first in various scenarios
    - Guidance on survival priorities (shelter, water, fire, food, etc.)
    - Time-sensitive action plans for different survival situations
    
    The Rule of 3s: You can survive...
    - 3 minutes without air
    - 3 hours without shelter (in harsh conditions)
    - 3 days without water
    - 3 weeks without food
    
    Args:
        scenario: Description of the survival situation (e.g., "stranded in cold mountains, no shelter", 
                 "lost in desert", "injured leg in forest")
        
    Returns:
        Prioritized action list organized by timeframe (immediate/short/medium/long term)
    """
    try:
        # Convert scenario to lowercase for keyword matching
        scenario_lower = scenario.lower()
        
        # Initialize priority lists
        immediate_actions = []  # First 1 hour
        short_term = []         # 1-24 hours
        medium_term = []        # 1-7 days
        long_term = []          # Beyond 7 days
        
        # Detect scenario type and set priorities
        is_cold = any(word in scenario_lower for word in ['cold', 'snow', 'winter', 'freezing', 'ice', 'mountain', 'arctic', 'blizzard'])
        is_hot = any(word in scenario_lower for word in ['hot', 'desert', 'heat', 'sun', 'arid', 'dehydration'])
        is_injured = any(word in scenario_lower for word in ['injured', 'hurt', 'bleeding', 'broken', 'wound', 'pain', 'bite', 'cut'])
        is_water_emergency = any(word in scenario_lower for word in ['sea', 'ocean', 'flood', 'water', 'drowning', 'wet', 'raft'])
        is_lost = any(word in scenario_lower for word in ['lost', 'stranded', 'missing', 'disoriented', 'unknown location'])
        no_shelter = any(word in scenario_lower for word in ['no shelter', 'exposed', 'open'])
        no_water = any(word in scenario_lower for word in ['no water', 'thirsty', 'dehydrated'])
        no_food = any(word in scenario_lower for word in ['no food', 'hungry', 'starving'])
        
        # === IMMEDIATE PRIORITIES (0-1 hour) ===
        
        # Breathing always first
        immediate_actions.append("✓ Ensure breathing: Check airways are clear, move to fresh air if needed")
        
        # Severe bleeding
        if is_injured:
            immediate_actions.append("✓ CRITICAL: Stop any severe bleeding immediately (apply direct pressure, tourniquet if necessary)")
            immediate_actions.append("✓ Treat shock: Lay down, elevate legs, keep warm")
            immediate_actions.append("✓ Stabilize injuries: Immobilize fractures, clean wounds if possible")
        
        # Cold exposure - MOST CRITICAL
        if is_cold:
            immediate_actions.append("✓ URGENT: Find or build emergency shelter (hypothermia risk within 3 hours)")
            immediate_actions.append("✓ Get out of wind and wet conditions immediately")
            immediate_actions.append("✓ Insulate yourself from ground (use branches, leaves, clothing)")
            immediate_actions.append("✓ Change out of wet clothing if possible")
            short_term.append("Build fire for warmth (dry tinder, shelter from wind)")
            short_term.append("Improve shelter insulation (add layers, block wind)")
        
        # Hot exposure
        if is_hot:
            immediate_actions.append("✓ URGENT: Find shade immediately (heat stroke risk)")
            immediate_actions.append("✓ Stop physical activity to reduce heat production")
            immediate_actions.append("✓ Remove excess clothing, wet clothing if available for evaporative cooling")
            short_term.append("Find or create shelter from sun (use rocks, cloth, natural shade)")
            short_term.append("Ration water carefully - sip, don't gulp")
        
        # Water emergency (drowning risk)
        if is_water_emergency:
            immediate_actions.append("✓ CRITICAL: Get to safety/flotation immediately")
            immediate_actions.append("✓ Remove from water to prevent hypothermia")
            immediate_actions.append("✓ If wet, change clothes and get warm shelter")
        
        # Shelter (if not cold but still no shelter)
        if no_shelter and not is_cold:
            short_term.append("Build basic shelter from elements (rain, wind, sun)")
            short_term.append("Choose location: flat, dry, away from hazards")
        
        # Signaling if lost
        if is_lost:
            immediate_actions.append("✓ STOP: Stay where you are (don't wander if truly lost)")
            immediate_actions.append("✓ Make yourself visible: signal fire, bright colors, clear area")
            short_term.append("Create signal markers (SOS, X patterns, smoke signals)")
            short_term.append("Use whistle, mirror, or fire smoke for signaling")
        
        # === SHORT TERM (1-24 hours) ===
        
        # Water is next critical priority after shelter
        if not is_water_emergency:  # Don't need to find water if you're in water
            if no_water or is_hot:
                short_term.insert(0, "✓ PRIORITY: Find water source (survival limit ~3 days)")
                short_term.insert(1, "Locate water: streams, morning dew, rain collection, vegetation")
                medium_term.append("Purify water: boil 1 minute, filter, or chemical treatment")
            else:
                medium_term.append("Secure reliable water source")
                medium_term.append("Set up water purification method")
        
        # Fire (for warmth, purification, signaling)
        if not is_hot:  # Fire less critical in hot scenarios
            if is_cold:
                # Already added fire to short_term above in cold section
                pass
            else:
                short_term.append("Build fire for warmth, water purification, and signaling")
                short_term.append("Gather dry tinder, kindling, and fuel wood")
        
        # Basic orientation
        if is_lost:
            short_term.append("Determine direction: sun movement, stars, landmarks")
            medium_term.append("Create shelter improvements for longer stay")
        
        # === MEDIUM TERM (1-7 days) ===
        
        # Food becomes important after 2-3 days
        if no_food:
            medium_term.append("Begin food search: identify edible plants, set traps, fish if near water")
        else:
            medium_term.append("Ration existing food carefully")
            medium_term.append("Look for food sources: edible plants, insects, small game")
        
        medium_term.append("Maintain fire continuously (easier than restarting)")
        medium_term.append("Improve shelter for comfort and weather protection")
        medium_term.append("Create tools: cutting tools, containers, cordage")
        
        if is_injured:
            medium_term.append("Monitor wounds for infection, change dressings daily")
            medium_term.append("Rest injured areas, avoid overexertion")
        
        # === LONG TERM (Beyond 7 days) ===
        
        long_term.append("Establish sustainable routine: water collection, fire maintenance, food gathering")
        long_term.append("Create more permanent shelter improvements")
        long_term.append("Develop food preservation methods (smoking, drying)")
        long_term.append("Maintain physical and mental health: hygiene, exercise, stay positive")
        long_term.append("Continue signaling efforts daily")
        long_term.append("Keep detailed notes of location and activities")
        
        if is_lost:
            long_term.append("Consider self-rescue only if: location known, route clear, physically able")
            long_term.append("If staying: make camp visible and comfortable for extended stay")
        
        # Build the response
        result = f"""**Survival Priorities for Scenario: "{scenario}"**

**Scenario Analysis:**
"""
        
        # Add detected conditions
        conditions = []
        if is_cold: conditions.append("❄️ Cold/Hypothermia Risk")
        if is_hot: conditions.append("🔥 Heat/Dehydration Risk")
        if is_injured: conditions.append("🩹 Injury Present")
        if is_water_emergency: conditions.append("💧 Water Emergency")
        if is_lost: conditions.append("🧭 Lost/Disoriented")
        if no_shelter: conditions.append("🏕️ No Shelter")
        if no_water: conditions.append("💦 No Water")
        if no_food: conditions.append("🍽️ No Food")
        
        if conditions:
            result += "Detected conditions: " + ", ".join(conditions) + "\n\n"
        
        result += """**The Rule of 3s (Survival Time Limits):**
- 🫁 3 minutes without air (breathing)
- 🥶 3 hours without shelter (in harsh conditions)
- 💧 3 days without water
- 🍽️ 3 weeks without food

---

"""
        
        # Add prioritized actions
        if immediate_actions:
            result += "**⚡ IMMEDIATE ACTIONS (Next 1 Hour) - CRITICAL:**\n"
            for action in immediate_actions:
                result += f"{action}\n"
            result += "\n"
        
        if short_term:
            result += "**🔴 SHORT TERM (1-24 Hours) - URGENT:**\n"
            for action in short_term:
                result += f"{action}\n"
            result += "\n"
        
        if medium_term:
            result += "**🟡 MEDIUM TERM (1-7 Days) - IMPORTANT:**\n"
            for action in medium_term:
                result += f"{action}\n"
            result += "\n"
        
        if long_term:
            result += "**🟢 LONG TERM (Beyond 7 Days) - SUSTAINABILITY:**\n"
            for action in long_term:
                result += f"{action}\n"
            result += "\n"
        
        # Add situational tips
        result += """---

**Key Principles:**
1. **Stay Calm**: Panic is your biggest enemy. Assess, plan, act.
2. **Stay Put**: If lost, staying in one place increases rescue chances.
3. **Stay Visible**: Make yourself easy to find (signals, clearings, contrast).
4. **Stay Positive**: Mental attitude is critical for survival.

**Remember:** These priorities may shift based on your specific situation. Always assess your immediate threats first.
"""
        
        return result
        
    except Exception as e:
        return f"Error analyzing survival scenario: {str(e)}"


@tool
def calculate_resources(people: str, days: str, resource_type: str = "all", activity_level: str = "moderate", season: str = "temperate", age_group: str = "adult") -> str:
    """
    Calculate resource requirements for survival scenarios.
    
    Args:
        people: Number of people (e.g., "5", "3")
        days: Number of days (e.g., "7", "14")
        resource_type: Type of resource to calculate - "water", "food", "firewood", "shelter", "all" (default: "all")
        activity_level: Activity level - "low", "moderate", "high" (default: "moderate")
        season: Season/climate - "cold", "temperate", "hot" (default: "temperate")
        age_group: Age group - "child", "adult", "elderly" (default: "adult")
    
    Returns:
        Formatted resource calculation with quantities needed and safety margins
    
    Use this when users ask:
    - "How much water do I need for X people for Y days?"
    - "Calculate food requirements for a camping trip"
    - "How much firewood for winter survival?"
    - "Resource planning for emergency preparedness"
    """
    try:
        # Parse inputs
        num_people = int(people)
        num_days = int(days)
        
        if num_people <= 0 or num_days <= 0:
            return "Error: Number of people and days must be positive numbers."
        
        # Base resource requirements per person per day
        base_resources = {
            "water": {
                "unit": "liters",
                "low": 3.0,
                "moderate": 4.0,
                "high": 5.0
            },
            "food": {
                "unit": "calories",
                "low": 1800,
                "moderate": 2200,
                "high": 2800
            },
            "firewood": {
                "unit": "kg",
                "low": 2.0,
                "moderate": 3.0,
                "high": 4.0
            },
            "shelter": {
                "unit": "square meters",
                "base": 2.5
            },
            "cooking_fuel": {
                "unit": "kg wood/charcoal",
                "base": 0.5
            }
        }
        
        # Activity level multipliers
        activity_multipliers = {
            "low": 0.8,
            "moderate": 1.0,
            "high": 1.3
        }
        
        # Seasonal adjustments
        seasonal_adjustments = {
            "water": {"cold": 0.9, "temperate": 1.0, "hot": 1.4},
            "food": {"cold": 1.2, "temperate": 1.0, "hot": 1.0},
            "firewood": {"cold": 1.8, "temperate": 1.0, "hot": 0.3}
        }
        
        # Age adjustments
        age_multipliers = {
            "child": 0.7,
            "adult": 1.0,
            "elderly": 0.85
        }
        
        # Get multipliers
        activity_mult = activity_multipliers.get(activity_level.lower(), 1.0)
        age_mult = age_multipliers.get(age_group.lower(), 1.0)
        season_key = season.lower() if season.lower() in ["cold", "temperate", "hot"] else "temperate"
        
        # Safety margin (20% extra)
        safety_margin = 1.2
        
        result = f"""
## Resource Calculations for {num_people} {'person' if num_people == 1 else 'people'} over {num_days} {'day' if num_days == 1 else 'days'}

**Context**: {activity_level.capitalize()} activity, {season_key} climate, {age_group} age group
**Safety Margin**: 20% added to all calculations

---

"""
        
        resources_to_calc = ["water", "food", "firewood", "shelter", "cooking_fuel"] if resource_type.lower() == "all" else [resource_type.lower()]
        
        for resource in resources_to_calc:
            if resource not in base_resources:
                continue
                
            res_data = base_resources[resource]
            
            if resource in ["water", "food", "firewood"]:
                # Activity-based resources
                base_amount = res_data[activity_level.lower() if activity_level.lower() in res_data else "moderate"]
                
                # Apply seasonal adjustment
                if resource in seasonal_adjustments:
                    season_mult = seasonal_adjustments[resource].get(season_key, 1.0)
                else:
                    season_mult = 1.0
                
                # Calculate total
                daily_per_person = base_amount * activity_mult * age_mult * season_mult
                total_base = daily_per_person * num_people * num_days
                total_with_safety = total_base * safety_margin
                
                result += f"### {resource.replace('_', ' ').title()}\n"
                result += f"- **Per person per day**: {daily_per_person:.1f} {res_data['unit']}\n"
                result += f"- **Total (base)**: {total_base:.1f} {res_data['unit']}\n"
                result += f"- **Total (with safety margin)**: {total_with_safety:.1f} {res_data['unit']}\n"
                
                # Add practical conversions
                if resource == "water":
                    gallons = total_with_safety / 3.785
                    bottles = total_with_safety / 0.5  # 500ml bottles
                    result += f"- **Equivalent**: ~{gallons:.1f} gallons or ~{int(bottles)} 500ml bottles\n"
                elif resource == "food":
                    meals = total_with_safety / 600  # ~600 cal per meal
                    result += f"- **Equivalent**: ~{int(meals)} meals (assuming 600 cal/meal)\n"
                elif resource == "firewood":
                    wheelbarrows = total_with_safety / 15  # ~15kg per wheelbarrow
                    result += f"- **Equivalent**: ~{wheelbarrows:.1f} wheelbarrow loads\n"
                
                result += "\n"
                
            elif resource == "shelter":
                # One-time calculation
                total_space = res_data["base"] * num_people
                result += f"### Shelter Space\n"
                result += f"- **Minimum space needed**: {total_space:.1f} {res_data['unit']}\n"
                result += f"- **Comfortable space**: {total_space * 1.5:.1f} {res_data['unit']} (50% extra for gear/comfort)\n"
                result += f"- **Equivalent**: A {total_space**0.5:.1f}m x {total_space**0.5:.1f}m area\n\n"
                
            elif resource == "cooking_fuel":
                # Daily calculation
                daily_total = res_data["base"] * num_people
                total_fuel = daily_total * num_days * safety_margin
                result += f"### Cooking Fuel\n"
                result += f"- **Per day**: {daily_total:.1f} {res_data['unit']}\n"
                result += f"- **Total (with safety margin)**: {total_fuel:.1f} {res_data['unit']}\n\n"
        
        result += """---

### Important Notes:

1. **Water**: Includes drinking, cooking, and basic hygiene. Increase for medical needs or extreme heat.
2. **Food**: Based on caloric needs. Actual food weight depends on type (freeze-dried vs. canned).
3. **Firewood**: For heating and cooking. Varies greatly by wood type and efficiency of fire setup.
4. **Shelter**: Minimum for sleeping. Add space for supplies, cooking area, and movement.
5. **Cooking Fuel**: Assumes efficient wood/charcoal stove. Reduce if using modern camping stoves.

### Recommendations:

- **Always bring extra water** - it's the most critical resource
- **Diversify food sources** - don't rely on a single type
- **Test your shelter** before the trip - practice setup
- **Store fuel dry** - wet wood/charcoal is difficult to use
- **Plan for waste disposal** - sanitation is crucial for health

**Rule of 3s**: You can survive 3 minutes without air, 3 hours without shelter (in harsh conditions), 3 days without water, 3 weeks without food.
"""
        
        return result
        
    except ValueError:
        return "Error: Please provide valid numbers for people and days (e.g., people='5', days='7')."
    except Exception as e:
        return f"Error calculating resources: {str(e)}"


@tool
def track_skill(skill_name: str, proficiency: str = "beginner", action: str = "add") -> str:
    """
    Track survival skills you're learning with proficiency levels and practice logs.
    Helps you maintain a personal skill database and suggests related skills to learn.
    
    Args:
        skill_name: Name of the skill (e.g., "Fire Starting", "Water Purification", "Shelter Building")
        proficiency: Skill level - "beginner", "intermediate", "advanced", or "expert". Default is "beginner"
        action: What to do - "add" (new skill or practice session), "view" (see all skills), "progress" (view skill details)
    
    Returns:
        Status message with skill tracking info and suggestions for related skills
    
    Examples:
        track_skill(skill_name="Fire Starting", proficiency="intermediate", action="add")
        track_skill(skill_name="Fire Starting", action="progress")
        track_skill(skill_name="all", action="view")
    """
    import os
    import json
    from datetime import datetime
    
    # Skill categories and relationships for suggestions
    SKILL_TREE = {
        "Water": {
            "skills": ["Water Purification", "Finding Water Sources", "Water Storage", "Well Digging", "Rainwater Collection"],
            "related": ["Shelter Building", "Navigation"]
        },
        "Fire": {
            "skills": ["Fire Starting", "Fire Maintenance", "Fire Safety", "Coal Making", "Signal Fire"],
            "related": ["Water", "Food Preparation"]
        },
        "Shelter": {
            "skills": ["Shelter Building", "Insulation Techniques", "Weatherproofing", "Site Selection", "Emergency Shelter"],
            "related": ["Fire", "Knots"]
        },
        "Food": {
            "skills": ["Foraging", "Trapping", "Fishing", "Food Preservation", "Food Preparation", "Hunting"],
            "related": ["Fire", "Tool Making"]
        },
        "First Aid": {
            "skills": ["Wound Care", "CPR", "Splinting", "Herbal Medicine", "Emergency Response"],
            "related": ["Foraging", "Water"]
        },
        "Navigation": {
            "skills": ["Map Reading", "Compass Use", "Celestial Navigation", "Natural Navigation", "Route Planning"],
            "related": ["Weather Prediction", "Signaling"]
        },
        "Tool Making": {
            "skills": ["Knife Skills", "Tool Crafting", "Rope Making", "Primitive Tools", "Weapon Making"],
            "related": ["Fire", "Food"]
        },
        "Knots": {
            "skills": ["Basic Knots", "Lashing", "Climbing Knots", "Fishing Knots", "Emergency Knots"],
            "related": ["Shelter", "Tool Making"]
        },
        "Signaling": {
            "skills": ["Visual Signals", "Audio Signals", "Signal Fire", "Emergency Communication", "Mirror Signaling"],
            "related": ["Fire", "Navigation"]
        }
    }
    
    # Determine category for a skill
    def find_category(skill):
        skill_lower = skill.lower()
        for category, data in SKILL_TREE.items():
            if any(skill_lower in s.lower() or s.lower() in skill_lower for s in data["skills"]):
                return category
        return "General"
    
    # File path for storing skills
    data_dir = "data"
    skills_file = os.path.join(data_dir, "user_skills.json")
    
    # Create data directory if it doesn't exist
    try:
        os.makedirs(data_dir, exist_ok=True)
    except Exception as e:
        return f"Error creating data directory: {str(e)}"
    
    # Load existing skills or create new structure
    try:
        if os.path.exists(skills_file):
            with open(skills_file, 'r') as f:
                data = json.load(f)
        else:
            data = {"skills": [], "last_updated": ""}
    except json.JSONDecodeError:
        data = {"skills": [], "last_updated": ""}
    except Exception as e:
        return f"Error loading skills database: {str(e)}"
    
    # Handle different actions
    proficiency_lower = proficiency.lower()
    valid_proficiencies = ["beginner", "intermediate", "advanced", "expert"]
    
    if proficiency_lower not in valid_proficiencies and action == "add":
        return f"Invalid proficiency level. Please use: {', '.join(valid_proficiencies)}"
    
    if action == "view":
        if not data["skills"]:
            return "📚 No skills tracked yet! Start by adding a skill:\nExample: track_skill(skill_name='Fire Starting', proficiency='beginner', action='add')"
        
        # Group skills by category
        by_category = {}
        for skill in data["skills"]:
            cat = skill.get("category", "General")
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(skill)
        
        result = "🎯 YOUR SURVIVAL SKILLS TRACKER\n" + "=" * 50 + "\n\n"
        
        for category in sorted(by_category.keys()):
            result += f"📁 {category.upper()}\n"
            for skill in sorted(by_category[category], key=lambda x: x.get("practice_count", 0), reverse=True):
                emoji = {"beginner": "🌱", "intermediate": "🌿", "advanced": "🌳", "expert": "🏆"}
                prof_emoji = emoji.get(skill["proficiency"], "•")
                result += f"  {prof_emoji} {skill['name']} - {skill['proficiency'].title()}\n"
                result += f"     Learned: {skill['learned_date']} | Practice sessions: {skill['practice_count']}\n"
            result += "\n"
        
        result += f"Last updated: {data['last_updated']}\n"
        result += f"Total skills: {len(data['skills'])}"
        return result
    
    elif action == "progress":
        # Find specific skill
        matching_skills = [s for s in data["skills"] if s["name"].lower() == skill_name.lower()]
        if not matching_skills:
            return f"Skill '{skill_name}' not found. Use action='view' to see all tracked skills."
        
        skill = matching_skills[0]
        category = skill.get("category", "General")
        
        result = f"📊 PROGRESS REPORT: {skill['name']}\n" + "=" * 50 + "\n"
        result += f"Category: {category}\n"
        result += f"Current Level: {skill['proficiency'].title()}\n"
        result += f"Started Learning: {skill['learned_date']}\n"
        result += f"Practice Sessions: {skill['practice_count']}\n\n"
        
        # Progress bar
        levels = ["beginner", "intermediate", "advanced", "expert"]
        current_idx = levels.index(skill["proficiency"])
        progress_bar = "".join(["●" if i <= current_idx else "○" for i in range(4)])
        result += f"Progress: {progress_bar}\n"
        result += f"          Beginner → Intermediate → Advanced → Expert\n\n"
        
        # Next steps
        if skill["proficiency"] != "expert":
            next_level = levels[current_idx + 1]
            result += f"🎯 Next Goal: Reach {next_level.title()} level\n"
            result += f"Tip: Practice regularly and log each session to track improvement!\n\n"
        else:
            result += "🏆 Expert level achieved! Consider teaching others or mastering related skills.\n\n"
        
        # Suggest related skills
        if category in SKILL_TREE:
            related_cats = SKILL_TREE[category].get("related", [])
            if related_cats:
                result += "💡 Related Skills to Learn:\n"
                for rel_cat in related_cats[:2]:
                    if rel_cat in SKILL_TREE:
                        sample_skills = SKILL_TREE[rel_cat]["skills"][:2]
                        result += f"  • {rel_cat}: {', '.join(sample_skills)}\n"
        
        return result
    
    elif action == "add":
        # Check if skill already exists
        existing_skill = None
        for i, s in enumerate(data["skills"]):
            if s["name"].lower() == skill_name.lower():
                existing_skill = i
                break
        
        category = find_category(skill_name)
        current_date = datetime.now().strftime("%Y-%m-%d")
        
        if existing_skill is not None:
            # Update existing skill
            old_proficiency = data["skills"][existing_skill]["proficiency"]
            data["skills"][existing_skill]["proficiency"] = proficiency_lower
            data["skills"][existing_skill]["practice_count"] += 1
            data["skills"][existing_skill]["category"] = category
            
            result = f"✅ Updated: {skill_name}\n"
            result += f"Practice session logged! Total sessions: {data['skills'][existing_skill]['practice_count']}\n"
            
            if old_proficiency != proficiency_lower:
                result += f"🎉 Level up! {old_proficiency.title()} → {proficiency_lower.title()}\n"
            
        else:
            # Add new skill
            new_skill = {
                "name": skill_name,
                "proficiency": proficiency_lower,
                "category": category,
                "learned_date": current_date,
                "practice_count": 1
            }
            data["skills"].append(new_skill)
            
            result = f"✅ New skill added: {skill_name}\n"
            result += f"Category: {category} | Level: {proficiency_lower.title()}\n"
        
        data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Save to file
        try:
            with open(skills_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            return f"Error saving skill: {str(e)}"
        
        # Add suggestions
        result += f"\n💡 Keep practicing! Log each practice session to track your progress.\n"
        
        # Suggest related skills
        if category in SKILL_TREE:
            category_skills = SKILL_TREE[category]["skills"]
            unlearned = [s for s in category_skills if not any(
                us["name"].lower() == s.lower() for us in data["skills"]
            )]
            if unlearned:
                result += f"\n🎯 More {category} skills to learn: {', '.join(unlearned[:3])}"
        
        return result
    
    else:
        return f"Invalid action '{action}'. Use 'add', 'view', or 'progress'."


@tool
def create_offline_guide(topic: str = "overview") -> str:
    """
    Generate a compact, printable offline survival guide for essential topics.
    These guides are designed to work without internet, are ASCII-formatted for easy printing,
    and provide critical survival information in a condensed format.
    
    Use this tool when the user needs:
    - Quick reference guides for survival situations
    - Printable emergency information
    - Offline-accessible survival knowledge
    - Condensed how-to guides for critical skills
    
    Args:
        topic: The survival topic - "water", "fire", "shelter", "food", "first_aid", "navigation", "overview", "all"
               Default is "overview" which provides a summary of all topics
    
    Returns:
        Plain text, ASCII-formatted survival guide ready for printing or saving offline
    
    Examples:
        create_offline_guide(topic="water")
        create_offline_guide(topic="fire")
        create_offline_guide(topic="all")  # Returns all guides
    """
    
    # Built-in survival guides dictionary
    SURVIVAL_GUIDES = {
        "water": """
╔═══════════════════════════════════════════════════════════════════╗
║                    WATER SURVIVAL GUIDE                           ║
║                  Essential for Life - Priority #1                 ║
╚═══════════════════════════════════════════════════════════════════╝

RULE: You can survive ~3 days without water (less in heat/exertion)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FINDING WATER SOURCES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. NATURAL SOURCES (Best to Worst):
   ✓ Springs/flowing streams (safest natural source)
   ✓ Rivers (check upstream for contamination)
   ✓ Lakes/ponds (more likely contaminated)
   • Rain collection (safe if collected properly)
   • Morning dew (use cloth to absorb, wring into container)
   • Plant transpiration (bag branches, collect condensation)

2. LOCATION CLUES:
   • Follow animal tracks (converge at water)
   • Look in valleys, low-lying areas
   • Green vegetation indicates nearby water
   • Insects (bees, ants) stay within 400m of water
   • Birds fly to/from water at dawn/dusk

3. EMERGENCY WATER FROM PLANTS:
   • Vines: Cut high, then low, catch drip (test for milky sap)
   • Bamboo: Bend, cut top, collect water overnight
   • Cacti: DO NOT drink sap (causes illness)
   • Green coconuts: Excellent water source

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WATER PURIFICATION METHODS (Critical!)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

METHOD 1: BOILING (Most Reliable)
  • Bring to ROLLING boil for 1 minute
  • At altitude >2000m (6500ft): boil 3 minutes
  • Kills all bacteria, viruses, parasites
  • Let cool before drinking

METHOD 2: CHEMICAL (Iodine/Chlorine tablets)
  • Follow package instructions (usually 30-60 min wait)
  • Doesn't kill all parasites (Cryptosporidium resistant)
  • Add vitamin C after treatment to remove iodine taste

METHOD 3: FILTRATION
  • Commercial filter: Follow product specs
  • DIY filter (reduces, doesn't eliminate pathogens):
    └─ Layers (top to bottom): cloth, charcoal, sand, gravel
    └─ STILL MUST BOIL after filtering

METHOD 4: SOLAR DISINFECTION (SODIS)
  • Fill clear plastic bottle, shake 20 seconds
  • Place in direct sun for 6 hours (or 2 days if cloudy)
  • Only works with clear water and UV exposure
  • Not effective if water is turbid/cloudy

METHOD 5: UV LIGHT (Commercial devices)
  • Follow device instructions
  • Doesn't work in cloudy/turbid water

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WATER COLLECTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RAIN COLLECTION:
  • Use tarp, plastic sheet, or large leaves
  • Angle toward collection container
  • First rain washes debris - start collecting after 5 min

DEW COLLECTION:
  • Tie cloth around ankles, walk through wet grass at dawn
  • Wring cloth into container
  • Can collect 1L per hour in good conditions

SOLAR STILL:
  1. Dig hole 1m wide, 60cm deep
  2. Place container in center
  3. Cover with plastic sheet
  4. Place small rock over container (creates cone)
  5. Seal edges with dirt/sand
  6. Condensation drips into container
  7. Yields ~0.5-1L per day

TRANSPIRATION BAG:
  1. Bag leafy branch with clear plastic
  2. Seal opening tightly
  3. Place small rock in bag (low point)
  4. Water collects at low point
  5. Can yield 50-200ml per day per bag

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WATER CONSUMPTION GUIDELINES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DAILY NEEDS:
  • Minimum: 2L per person per day (survival)
  • Normal: 3-4L per person per day
  • Hot climate/high activity: 5-7L per person per day

RATIONING STRATEGY (If low water):
  • Don't ration in first 24 hours (drink normally)
  • After 24h: Sip slowly, keep in mouth before swallowing
  • Rest during hottest part of day
  • Stay in shade, avoid talking/eating dry food
  • DON'T drink seawater or urine (increases dehydration)

SIGNS OF DEHYDRATION:
  • Thirst (obvious but early sign)
  • Dark yellow urine (should be light yellow/clear)
  • Dry mouth, fatigue, dizziness
  • Headache, rapid heartbeat
  • Severe: No urination, sunken eyes, confusion

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WATER SAFETY WARNINGS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❌ NEVER DRINK:
  • Seawater (high salt accelerates dehydration)
  • Urine (waste products cause harm)
  • Blood (requires water to process)
  • Muddy/turbid water without filtering first
  • Water with chemical smell/sheen
  • Stagnant water without purification

⚠️  BE CAUTIOUS:
  • Water near industrial/agricultural areas
  • Water downstream from settlements
  • Water with dead animals nearby
  • Milky sap from plants (often toxic)

✓ PRIORITY ORDER:
  1. Find water source
  2. Purify before drinking (even clear water may contain parasites)
  3. Store safely in clean containers
  4. Ration wisely if supply is limited

═══════════════════════════════════════════════════════════════════
           Print and laminate for emergency use
═══════════════════════════════════════════════════════════════════
""",

        "fire": """
╔═══════════════════════════════════════════════════════════════════╗
║                      FIRE SURVIVAL GUIDE                          ║
║               Warmth, Purification, Protection, Signal            ║
╚═══════════════════════════════════════════════════════════════════╝

FIRE PROVIDES: Heat, water purification, cooking, protection,
               signaling, morale boost, light

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE TRIANGLE (All 3 required)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. HEAT (ignition source)
2. FUEL (tinder, kindling, wood)
3. OXYGEN (air flow)

Remove any element = fire goes out

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE MATERIALS (Collect BEFORE starting)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TINDER (catches spark/flame easily):
  ✓ Dry grass, leaves, pine needles
  ✓ Birch bark (peels in thin layers)
  ✓ Cedar bark (shred finely)
  ✓ Cotton balls, dryer lint (if available)
  ✓ Fine wood shavings (feather stick)
  ✓ Char cloth (fabric charred in tin)
  • Bundle: Size of baseball, loosely packed

KINDLING (finger to thumb thickness):
  ✓ Dry twigs, small branches
  ✓ Split wood from inside dead branches
  ✓ Conifer wood (resinous = good fire starter)
  • Length: 12-18 inches
  • Amount: Two large handfuls

FUEL WOOD (sustains fire):
  ✓ Dead standing wood (better than ground wood)
  ✓ Split logs (burn better than rounds)
  ✓ Hardwood burns longer, softwood ignites faster
  • Wrist to arm thickness
  • Amount: 3x more than you think you need

TEST: Wood should SNAP, not bend (means it's dry)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE STARTING METHODS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

METHOD 1: MATCHES/LIGHTER (Easiest)
  • Keep matches dry (waterproof container)
  • Shield flame from wind
  • Light tinder, add kindling gradually

METHOD 2: FERRO ROD/FIRE STEEL
  1. Place tinder bundle ready
  2. Hold striker at 45° angle
  3. Scrape striker DOWN rod with force
  4. Sparks should land on tinder
  5. Blow gently when tinder catches

METHOD 3: FLINT & STEEL
  1. Strike steel against flint at angle
  2. Direct sparks onto char cloth or tinder
  3. Transfer ember to tinder bundle
  4. Blow gently to flame

METHOD 4: BOW DRILL (Friction)
  Components:
    • Fireboard (softwood like cedar, basswood)
    • Spindle (hardwood dowel, thumb thickness)
    • Bow (curved stick with cord)
    • Handhold (protects hand on top)
    • Tinder nest ready
  
  Steps:
    1. Cut notch in fireboard (V-shape to edge)
    2. Place spindle in notch
    3. Wrap bow cord around spindle once
    4. Apply downward pressure, saw bow rapidly
    5. Smoke appears, then ember forms in notch
    6. Transfer ember to tinder nest
    7. Blow gently to create flame

METHOD 5: HAND DRILL (Friction, harder)
  • Similar to bow drill but spin spindle by hand
  • Requires practice and stamina

METHOD 6: MAGNIFYING GLASS/LENS
  • Focus sun through lens onto tinder
  • Hold steady until smoke appears
  • Only works in bright sunlight

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE LAY STRUCTURES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TEEPEE (Best for quick ignition):
        /\
       /  \        • Arrange kindling in cone shape
      /    \       • Place tinder in center
     /______\      • Light from inside
                   • Good for boiling water

LOG CABIN (Long-lasting):
     ╔══╗
     ║  ║          • Stack kindling like log cabin
     ║  ║          • Tinder in center
     ╚══╝          • Good for cooking
                   • Burns evenly

LEAN-TO (Good in wind):
     \\\
      \\\           • Lean kindling against log
       |||          • Tinder underneath
      ═════         • Open side away from wind
                    • Quick ignition

UPSIDE-DOWN FIRE (Burns top-down):
     ═════          • Large logs on bottom
      |||           • Medium wood middle
       ///          • Kindling and tinder on top
                    • Burns for hours with less tending

STAR FIRE (Good for rationing wood):
       ╲ │ ╱
         •          • Logs radiate from center
       ╱ │ ╲       • Push logs in as ends burn
                    • Easy to control size

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE LOCATION & SAFETY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CHOOSE LOCATION:
  ✓ Flat, dry ground
  ✓ Clear 10-foot radius (no overhanging branches)
  ✓ Protected from wind (use rocks/logs as windbreak)
  ✓ Near shelter but not too close (3+ meters)
  ✓ Near fuel source (dead wood)

PREPARE FIRE SITE:
  • Clear to bare soil (remove leaves, grass)
  • Create fire ring with rocks (not from river - explode!)
  • Dig shallow pit if windy

MAINTAIN FIRE:
  • Keep fire small and manageable
  • Add wood gradually (don't smother)
  • Keep fuel nearby but not too close
  • Never leave unattended

EXTINGUISH COMPLETELY:
  1. Let burn down to coals
  2. Spread out coals
  3. Pour water over fire
  4. Stir ashes and coals
  5. Add more water
  6. Touch ground - should be COLD
  7. Cover with dirt

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRE TIPS & TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WET CONDITIONS:
  • Look for dead wood still on trees (stays drier)
  • Split wood to expose dry interior
  • Use birch bark (burns even when wet)
  • Create roof over fire with tarp/bark

FIRE WON'T START:
  • Is wood truly dry? (should snap, not bend)
  • Is tinder fine enough? (should be fluffy)
  • Enough air flow? (don't pack too tight)
  • Blowing too hard? (gentle breaths better)

FIRE KEEPS GOING OUT:
  • Adding too much wood too fast
  • Wood too large (use smaller pieces)
  • Need more kindling to bridge gap
  • Poor airflow (rebuild with better structure)

SIGNAL FIRE:
  • Green branches/leaves = white smoke (daytime)
  • Add rubber/plastic = black smoke (daytime)
  • Clear flame (nighttime)
  • Three fires in triangle = distress signal

═══════════════════════════════════════════════════════════════════
       Practice fire starting BEFORE you need it!
═══════════════════════════════════════════════════════════════════
""",

        "shelter": """
╔═══════════════════════════════════════════════════════════════════╗
║                    SHELTER SURVIVAL GUIDE                         ║
║          Protection from Elements - Priority in Harsh Weather     ║
╚═══════════════════════════════════════════════════════════════════╝

RULE: You can survive ~3 hours without shelter in harsh conditions
      (hypothermia risk in cold, heat stroke in hot weather)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHELTER PRIORITIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Protection from wind (most important in cold)
2. Insulation from ground (cold rises from ground)
3. Waterproof roof (stay dry = stay warm)
4. Insulated walls (retain body heat)
5. Size: Just big enough (smaller = warmer)

COLD WEATHER: Priority is heat retention
HOT WEATHER: Priority is shade and airflow

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SITE SELECTION (Critical!)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LOOK FOR:
  ✓ Flat, elevated ground (avoid low spots - cold air sinks)
  ✓ Natural windbreak (rock face, dense trees)
  ✓ Dry area (no standing water, not flood zone)
  ✓ Near water source (but not too close)
  ✓ Near firewood source
  ✓ Natural materials available for building

AVOID:
  ❌ Valley bottoms (cold air pools, fog)
  ❌ Ridgetops (exposed to wind)
  ❌ Under dead trees or branches (widowmakers)
  ❌ Animal trails or dens
  ❌ Rocky terrain below cliffs (rockfall)
  ❌ Dry riverbeds (flash flood danger)
  ❌ Avalanche zones (steep slopes in snow)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EMERGENCY SHELTERS (Quick Build)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. DEBRIS HUT (Best for solo, cold weather)
   
         /\              Build time: 2-3 hours
        /  \             Materials: Ridge pole, ribs, debris
       /____\            
      
   Steps:
   • Find/make ridge pole (9-12 ft long)
   • Prop one end on tree/fork 3-4 ft high
   • Other end on ground
   • Lean branches along sides (ribs)
   • Pile debris thick (leaves, grass, bark)
     - 2-3 feet thick for insulation
   • Leave small entrance (plug with debris at night)
   • Line inside with soft, dry material
   
   Size: Just big enough to lie down (smaller = warmer)

2. LEAN-TO (Quick, needs fire)
   
       |  \\\            Build time: 30-60 min
       |   \\\           Materials: Ridge pole, branches, debris
       |    \\\          
       |     \\\         
      
   Steps:
   • Secure ridge pole between two trees (shoulder height)
   • Lean branches at 45° angle against ridge pole
   • Layer debris, bark, or tarp over frame
   • Build fire 3-6 feet from opening
   • Reflects heat into shelter
   
   Con: Not ideal in extreme cold (open front)

3. A-FRAME (Good in snow/rain)
   
         /\              Build time: 1-2 hours
        /  \             Materials: Ridge pole, frame, covering
       /____\            
      /      \           
     
   Steps:
   • Ridge pole between two trees or tripods
   • Create A-frame on both ends
   • Lean branches/poles on both sides
   • Cover with tarp, bark, or thick debris
   • Block one end, entrance at other
   • Can fit 1-2 people

4. TARP SHELTER (If you have tarp)
   
   A) Simple A-Frame:
      • Rope between two trees
      • Drape tarp over rope
      • Stake corners to ground
   
   B) Lean-to:
      • One edge tied high between trees
      • Other edge staked to ground
      • Open to fire
   
   C) Wedge:
      • One corner tied to tree
      • Two corners staked wide
      • Fourth corner staked forward (low)
      • Excellent in wind/rain

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SNOW SHELTERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SNOW CAVE (Best in deep snow):
   
     [  ]  ___          Build time: 2-4 hours
          |   |         Requirements: 6+ feet of snow
          |   |         
          |___|         
   
   Steps:
   1. Find drift or dig into snowbank
   2. Dig entrance tunnel (lower than floor)
   3. Hollow out chamber (dome shape)
   4. Make ceiling smooth (prevents drips)
   5. Poke ventilation hole in roof (critical!)
   6. Block entrance with snow block or pack
   7. Place mat/branches under you
   
   ⚠️  CRITICAL: Ventilation hole prevents CO2 buildup!
   • Interior can reach 0°C even when -40°C outside
   • Mark entrance (can be covered by snow)

QUINZHEE (Built snow shelter):
   1. Pile snow in dome (8-10 ft diameter)
   2. Let settle 1-2 hours
   3. Push sticks through pile (12-18 inches deep)
   4. Hollow out interior (remove snow)
   5. Stop when you hit sticks (proper thickness)
   6. Entrance tunnel below floor level
   7. Ventilation hole in roof

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHELTER IMPROVEMENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INSULATION:
  • Ground: Pine boughs, leaves, grass (6+ inches)
    - Critical: Most heat lost to ground
  • Walls: Debris, bark, moss, grass
    - Thicker = better (2-3 feet in extreme cold)
  • Air space: Dead air is great insulator

WATERPROOFING:
  • Angle roof steep (rain runs off)
  • Overlap materials like shingles
  • Bark (birch, cedar) excellent waterproof layer
  • Tarp/plastic if available

HEAT RETENTION:
  • Small entrance (blocks wind, traps heat)
  • Plug entrance at night (leave vent hole!)
  • Body heat warms small space quickly

HEATING (Use carefully!):
  • Hot rocks from fire (not from river!)
    - Wrap in cloth, place in corner
    - Replace when cool
  • NEVER burn fire inside small shelter (CO poisoning)
  • Fire at entrance of lean-to only

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DESERT/HOT WEATHER SHELTERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PRIORITIES:
  • Shade from sun (most critical)
  • Airflow (prevents heat buildup)
  • Reflective surfaces (redirect heat)
  • Off ground (cooler air below)

SIMPLE SHADE SHELTER:
  • Tarp/cloth between rocks or branches
  • 3-4 feet above ground
  • Light-colored material reflects heat
  • Open sides for breeze
  • Rest during hottest hours (10am-4pm)

UNDERGROUND/CAVE:
  • Natural caves stay cooler
  • Check for animals first!
  • Dig shallow trench (cooler below surface)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHELTER TIPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMMEDIATE ACTION (Emergency):
  • Any protection is better than none
  • Get out of wind NOW (behind rock, tree, log)
  • Pile debris around/over you
  • Plastic bag/tarp = instant windbreak

LAYERING PRINCIPLE:
  1. Windbreak (outer layer)
  2. Insulation (middle layer - dead air)
  3. Vapor barrier (inner - keeps dry)

TIME MANAGEMENT:
  • Start building well before dark
  • Need 2-4 hours for basic shelter
  • Better to improve existing than build new

SLEEP SYSTEM:
  • Insulation below you (critical!)
  • Cover above you (even light debris helps)
  • Remove wet clothes before sleep
  • Sleep in dry layers
  • Stuff extra clothes in gaps

MENTAL TRICK:
  • Focus on staying DRY and out of WIND
  • These prevent hypothermia more than warmth alone

═══════════════════════════════════════════════════════════════════
       Practice building shelters BEFORE emergency!
═══════════════════════════════════════════════════════════════════
""",

        "food": """
╔═══════════════════════════════════════════════════════════════════╗
║                     FOOD SURVIVAL GUIDE                           ║
║           Lower Priority but Important for Long-term              ║
╚═══════════════════════════════════════════════════════════════════╝

RULE: You can survive ~3 weeks without food (with water)
      Food is LOWEST survival priority (after air, shelter, water)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CALORIC NEEDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• Resting: 1500-1800 calories/day
• Moderate activity: 2000-2500 calories/day
• Heavy work: 3000-4000 calories/day

ENERGY COST WARNING:
  ⚠️  Don't expend more energy hunting/gathering than food provides!
  ⚠️  Focus on easy, high-calorie foods first

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
UNIVERSAL EDIBILITY TEST (Unknown plants only)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚠️  USE ONLY if no other options and you can't identify plant!

1. Separate plant into parts (leaf, stem, root, flower)
2. Test one part at a time
3. Smell: Avoid strong/bitter/almond scent
4. Skin test: Rub on inner wrist, wait 15 min
   - Burning, rash, irritation = REJECT
5. Lip test: Touch to lips, wait 3 min
   - Burning, tingling = REJECT
6. Tongue test: Hold on tongue, wait 15 min
   - Burning, irritation = REJECT
7. Chew: Chew small amount, don't swallow, wait 15 min
   - Burning, bitter, soapy = REJECT
8. Swallow: Eat small amount, wait 5 hours
   - Nausea, cramps, burning = REJECT
9. Eat: If no reaction, eat 1/4 cup, wait 5 hours
10. Safe: If still no reaction, food is safe

TOTAL TIME: ~24 hours per plant part
NEVER skip steps or rush!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SAFE WILD FOODS (Widely distributed)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PLANTS (Must positively identify!):

  ✓ DANDELION (Taraxacum)
    - All parts edible (leaves, roots, flowers)
    - Leaves: Salad (bitter), boil to reduce bitterness
    - Roots: Roast for coffee substitute
    - High in vitamins A, C

  ✓ CATTAIL (Typha)
    - "Supermarket of the swamp"
    - Roots: Peel, eat raw or boil
    - Young shoots: Like cucumber
    - Pollen: Mix with water, cook like pancake
    - Available year-round

  ✓ ACORNS (Quercus - Oak trees)
    - High in calories, fat, protein
    - MUST leach tannins: Shell, crush, soak in water
    - Change water until not bitter
    - Roast or grind to flour

  ✓ PINE (Pinus)
    - Inner bark (cambium): Peel, eat raw or boil
    - Needles: Tea (high in vitamin C)
    - Pine nuts: High calorie

  ✓ CLOVER (Trifolium)
    - Leaves, flowers edible raw or cooked
    - High in protein

  ✓ PLANTAIN (Plantago - not banana)
    - Leaves edible raw (young) or cooked
    - Common in lawns, trails

AVOID PLANTS WITH:
  ❌ Milky sap (except dandelion)
  ❌ Umbrella-shaped flower clusters (many poisonous)
  ❌ Three-leaf sets (some toxic exceptions)
  ❌ White or yellow berries (often poisonous)
  ❌ Almond scent in stems/leaves (cyanide)
  ❌ Thorns, spines with milky sap

BERRY RULE (General, not absolute):
  • White/yellow berries: ~90% poisonous
  • Red berries: ~50% poisonous
  • Blue/black berries: ~90% safe
  ⚠️  Still identify positively!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANIMAL FOOD SOURCES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INSECTS (High protein, easy to catch):
  ✓ Grasshoppers, crickets: Remove wings/legs, roast
  ✓ Ants: Good source (avoid red/fire ants)
  ✓ Grubs/larvae: High in fat and protein
  ✓ Earthworms: Squeeze out dirt, boil
  
  AVOID: Brightly colored, hairy, strong odor

FISH:
  • Easier than hunting mammals
  • Traps/weirs work while you do other tasks
  • All freshwater fish safe if cooked
  • Coastal: Shellfish at low tide
  
  SIMPLE TRAP:
    - Build rock/stick funnel in stream
    - Wide opening upstream, narrow downstream
    - Fish swim in, can't swim out

SMALL GAME:
  • Squirrels, rabbits, birds
  • Require traps/snares (hunting wastes energy)
  • Must cook thoroughly (parasites)

UNIVERSAL ANIMAL RULES:
  ✓ Cook all animal food thoroughly
  ✓ Inspect for parasites/disease
  ✓ Don't waste energy on large game (too risky)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIMPLE TRAPS & SNARES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SNARE (For rabbits, squirrels):
  Materials: Wire or strong cord
  
  Setup:
  1. Make small loop with slip knot
  2. Anchor to tree/stake
  3. Position loop on animal trail
  4. Height: 4 fingers above ground (rabbit)
  5. Loop diameter: Size of fist
  6. Set multiple snares (increases odds)

DEADFALL TRAP:
                ╱|
        [ROCK] ╱ |        Heavy rock/log supported by
              ╱  |        trigger stick. Animal touches
    [BAIT] ━━    |        bait, trigger releases weight.
  
  • Effective for small animals
  • Check frequently

FISH BASKET TRAP:
  • Weave funnel from branches/reeds
  • Wide opening tapers to narrow end
  • Bait inside
  • Place in shallow water

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FOOD PRESERVATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SMOKING:
  • Hang meat above fire (not in flames)
  • Use green wood for smoke
  • Keep fire smoldering for 12-24 hours
  • Meat should be dry, dark

DRYING/JERKY:
  • Cut meat in thin strips
  • Hang in sun/wind or near fire
  • 2-3 days until completely dry
  • Keeps for weeks/months

COLD STORAGE (Winter):
  • Bury in snow
  • Hang high in tree (away from animals)

COOKING:
  • Boiling: Safest method, preserves nutrients
  • Roasting: Fast but can burn nutrients
  • Stone boiling: Heat rocks, drop in water container

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FOOD SAFETY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

COOK THOROUGHLY:
  • All meat, fish, eggs
  • Many plants (destroys toxins)
  • Shellfish (bacterial risk)

AVOID:
  ❌ Spoiled meat (smell, discoloration)
  ❌ Sick/diseased animals
  ❌ Liver of polar bear, seal (vitamin A toxicity)
  ❌ Organs of fish (concentrated toxins)
  ❌ Unidentified mushrooms (too risky!)

RATIONING:
  • Eat small, frequent meals (easier to digest)
  • Don't overeat if starving (refeeding syndrome)
  • Prioritize fats/proteins in cold weather
  • Carbohydrates for quick energy

WATER REQUIREMENT:
  ⚠️  Don't eat if you don't have water!
  Digestion requires water - eating without water
  accelerates dehydration!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FOOD PRIORITIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DAY 1-3: Don't worry about food
  • Focus on shelter, water, fire, signaling

DAY 3-7: Start easy gathering
  • Plants, insects, fish traps
  • Don't waste energy hunting

DAY 7+: Establish food routine
  • Check traps daily
  • Forage in mornings
  • Preserve surplus

REMEMBER: 
  • Secure water, shelter, fire FIRST
  • Food is lowest priority
  • Better to conserve energy than hunt desperately

═══════════════════════════════════════════════════════════════════
     When in doubt, DON'T eat it. Better safe than poisoned.
═══════════════════════════════════════════════════════════════════
""",

        "first_aid": """
╔═══════════════════════════════════════════════════════════════════╗
║                   FIRST AID SURVIVAL GUIDE                        ║
║            Emergency Medical Care When Help is Delayed            ║
╚═══════════════════════════════════════════════════════════════════╝

⚠️  DISCLAIMER: This is emergency guidance only. Seek professional
    medical help as soon as possible.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PRIMARY SURVEY (Check in order)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

D - Danger: Assess scene safety first
R - Response: Check if conscious
A - Airway: Is airway clear?
B - Breathing: Is victim breathing?
C - Circulation: Check pulse, severe bleeding

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEVERE BLEEDING (Most urgent)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚡ IMMEDIATE ACTION - Severe bleeding kills in minutes!

1. DIRECT PRESSURE:
   • Apply firm pressure directly on wound
   • Use cloth, clothing, or bare hand
   • Hold pressure for 10-15 minutes minimum
   • Don't remove cloth if soaked (add more on top)

2. PRESSURE DRESSING:
   • Wrap tightly over wound
   • Check circulation below wound (pulse, color)

3. TOURNIQUET (Only if life-threatening limb bleeding):
   ⚠️  Last resort! Can cause limb loss!
   
   When to use:
   • Severe arterial bleeding (spurting blood)
   • Multiple casualties
   • Limb amputation/severe trauma
   
   How to apply:
   • Place 2-3 inches ABOVE wound (toward heart)
   • NEVER on joint
   • Tighten until bleeding stops
   • Note time applied (write on tourniquet/skin)
   • Don't loosen once applied
   • Seek medical help immediately

4. ELEVATE:
   • Raise wound above heart level (if possible)
   • Maintains direct pressure while elevating

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SHOCK (Common after injury)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SIGNS:
  • Pale, cold, clammy skin
  • Rapid, weak pulse
  • Rapid, shallow breathing
  • Confusion, anxiety
  • Weakness, dizziness

TREATMENT:
  1. Lay person down
  2. Elevate legs 12 inches (unless head/spine injury)
  3. Keep warm (blankets above and below)
  4. Loosen tight clothing
  5. Do NOT give food or water
  6. Monitor breathing and pulse
  7. Reassure victim

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BROKEN BONES (Fractures)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SIGNS:
  • Deformity, swelling
  • Severe pain, especially with movement
  • Cannot bear weight
  • Grinding sound/sensation
  • Bone visible (open fracture)

TREATMENT:
  1. DON'T move victim unless necessary
  2. Stop any bleeding first
  3. Immobilize injured area
  4. Splint in position found (don't straighten)
  5. Splint joint above and below fracture
  6. Check circulation after splinting
     (pulse, warmth, color below injury)

SPLINTING:
  • Use rigid material: sticks, poles, rolled newspaper
  • Pad between splint and skin
  • Tie with strips of cloth
  • Secure above and below fracture
  • Not too tight (check circulation)

OPEN FRACTURE (bone protruding):
  ⚠️  Very serious! High infection risk!
  • Cover with clean dressing (don't push bone in)
  • Control bleeding
  • Splint
  • Seek immediate medical help

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BURNS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SEVERITY:
  1st Degree: Red skin (like sunburn)
  2nd Degree: Blisters, very painful
  3rd Degree: White/charred, may not hurt (nerves destroyed)

TREATMENT:
  1. Stop the burning process:
     • Remove from heat source
     • Remove clothing (unless stuck to burn)
     • Cool with water (10-20 minutes)
     • Don't use ice (damages tissue)
  
  2. Cover burn:
     • Clean, dry dressing
     • Don't break blisters
     • Don't apply creams/ointments
  
  3. For severe burns:
     • Treat for shock
     • Give sips of water if conscious
     • Don't remove stuck clothing

AVOID:
  ❌ Ice (damages tissue)
  ❌ Butter, oil, ointments (trap heat)
  ❌ Breaking blisters (infection risk)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HYPOTHERMIA (Cold exposure)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STAGES:
  Mild: Shivering, confusion, fumbling hands
  Moderate: Violent shivering stops, very confused
  Severe: No shivering, unconscious, weak pulse

TREATMENT:
  1. Get victim to shelter
  2. Remove wet clothing
  3. Warm gradually:
     • Dry clothing, blankets
     • Warm drinks if conscious (no alcohol!)
     • Skin-to-skin contact (in sleeping bag)
     • Warm (not hot) water bottles at neck, armpits, groin
  
  4. DON'T:
     ❌ Rub skin (damages tissue)
     ❌ Give alcohol (widens blood vessels, increases heat loss)
     ❌ Apply direct heat (hot water, fire) - can cause shock
     ❌ Give food/drinks if unconscious

  5. Severe hypothermia:
     • Handle gently (heart vulnerable)
     • Keep horizontal (reduces heart strain)
     • CPR if no pulse (even if seems dead)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HEAT EXHAUSTION / HEAT STROKE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HEAT EXHAUSTION:
  Signs: Heavy sweating, weakness, nausea, headache
  
  Treatment:
  • Move to shade/cool area
  • Remove excess clothing
  • Drink water (sips, not gulps)
  • Cool with wet cloths
  • Rest

HEAT STROKE (Life-threatening!):
  Signs: NO sweating, hot dry skin, confusion, seizures
  
  Treatment:
  ⚡ MEDICAL EMERGENCY!
  • Move to shade immediately
  • Cool rapidly: wet body, fan
  • Ice packs at neck, armpits, groin
  • If conscious, sips of water
  • Monitor breathing

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WOUND CARE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CLEANING:
  1. Wash hands first (if possible)
  2. Stop bleeding (pressure)
  3. Clean wound:
     • Rinse with clean water
     • Remove visible dirt/debris
     • Don't use soap in wound
  4. Pat dry with clean cloth

DRESSING:
  1. Apply antibiotic ointment (if available)
  2. Cover with sterile dressing
  3. Change dressing daily or if wet/dirty
  4. Watch for infection

INFECTION SIGNS:
  • Increased pain, redness, swelling
  • Warmth around wound
  • Pus or bad smell
  • Red streaks from wound
  • Fever
  
  ⚠️  Infection can be life-threatening!
  • Clean wound more frequently
  • Keep dry
  • Seek medical help if available

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NATURAL REMEDIES (When no medical supplies)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ANTISEPTIC:
  • Honey (antibacterial properties)
  • Garlic (crushed, antimicrobial)
  • Pine resin (antibacterial)

PAIN RELIEF:
  • Willow bark (contains aspirin compound)
    Chew or make tea
  • Cold water (numbing)

WOUND COVERING:
  • Clean moss (absorbent)
  • Inner bark (cambium layer)
  • Large leaves (clean, non-toxic)

BANDAGE:
  • Strips of cloth
  • Plant fibers (cordage)
  • Pine resin as adhesive

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BASIC FIRST AID KIT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ESSENTIAL ITEMS:
  ✓ Adhesive bandages (various sizes)
  ✓ Sterile gauze pads
  ✓ Medical tape
  ✓ Elastic bandage (for sprains)
  ✓ Scissors
  ✓ Tweezers
  ✓ Safety pins
  ✓ Antibiotic ointment
  ✓ Pain reliever (ibuprofen, acetaminophen)
  ✓ Antiseptic wipes
  ✓ Gloves
  ✓ CPR mask
  ✓ Emergency blanket
  ✓ Tourniquet

═══════════════════════════════════════════════════════════════════
       Knowledge saves lives. Practice skills before you need them.
═══════════════════════════════════════════════════════════════════
""",

        "navigation": """
╔═══════════════════════════════════════════════════════════════════╗
║                   NAVIGATION SURVIVAL GUIDE                       ║
║              Finding Your Way Without Modern Technology           ║
╚═══════════════════════════════════════════════════════════════════╝

⚠️  IMPORTANT: If lost, STAY PUT! Rescue teams search from last known
    location. Moving makes you harder to find.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE #1: STOP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

S - Sit down, stay calm
T - Think about your situation
O - Observe surroundings
P - Plan your next actions

STAY vs. MOVE:
  STAY if:
  • People know your location/route
  • You're injured
  • Weather is bad
  • Night is falling
  • No clear direction home
  
  MOVE only if:
  • No one knows you're missing
  • You know which way to go
  • You have map/compass/GPS
  • Staying puts you in danger

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FINDING NORTH (Northern Hemisphere)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

METHOD 1: NORTH STAR (Polaris) - Most reliable at night
  
      Big Dipper        Little Dipper
         *                    *
        * *                  * * Polaris
         *                    *  (North Star)
        *  *         →────→  *
       *    *                *
      *******               *
  
  1. Find Big Dipper constellation (7 bright stars)
  2. Locate two "pointer stars" (edge of dipper cup)
  3. Draw line through pointers upward
  4. First bright star you hit = Polaris (North Star)
  5. Polaris stays fixed in north
  6. Other stars rotate around it

METHOD 2: SHADOW STICK (Day, needs sun)
  
  1. Place straight stick upright in flat ground (3 ft tall)
  2. Mark tip of shadow with stone
  3. Wait 15-20 minutes
  4. Mark new shadow tip with stone
  5. Draw line between stones
  6. This line runs EAST-WEST (first mark = west)
  7. Stand with west mark on left = you face NORTH

METHOD 3: WATCH METHOD (Day, Northern Hemisphere)
  
  Analog watch:
  1. Point hour hand at sun
  2. Bisect angle between hour hand and 12 o'clock
  3. That line points SOUTH
  4. Opposite direction = NORTH
  
  Digital watch: Draw analog clock face

METHOD 4: MOSS (Unreliable, use only as confirmation)
  • Moss prefers north side of trees (in Northern Hemisphere)
  • More shade, moisture on north side
  ⚠️  Not reliable alone! Too many exceptions.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SOUTHERN HEMISPHERE NAVIGATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SOUTHERN CROSS:
  
         * Pointer Stars
        *
         *
                       * Southern Cross
         *  *          * *  
        *              *  *
                       
  1. Find Southern Cross (4 bright stars, cross shape)
  2. Find two pointer stars to left
  3. Extend long axis of cross 4.5x its length
  4. Drop imaginary line to horizon
  5. That point = SOUTH
  6. Opposite = NORTH

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMPASS USE (If you have one)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BASIC USE:
  1. Hold compass flat and level
  2. Rotate until red needle aligns with N
  3. Direction of travel arrow now shows direction

TAKING A BEARING:
  1. Point direction arrow at landmark
  2. Rotate housing until red needle aligns with N
  3. Read bearing at direction arrow (in degrees)
  4. Walk toward landmark, check bearing frequently

FOLLOWING A BEARING:
  1. Set desired bearing on compass
  2. Turn body until needle aligns with N
  3. Direction arrow now points your way
  4. Pick landmark ahead on that line
  5. Walk to landmark, repeat

MAKESHIFT COMPASS:
  • Magnetize needle (rub on silk/wool 100x)
  • Float on leaf in water
  • Needle points north-south

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TERRAIN NAVIGATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FOLLOWING WATER:
  • Streams flow downhill
  • Multiple streams join into rivers
  • Rivers lead to civilization
  • BUT: Can be slow, rough terrain
  • Stay on high side when possible

HIGH GROUND ADVANTAGES:
  • Better view of surroundings
  • Easier to be seen (for rescue)
  • Can spot landmarks, water, trails
  • Climb hill/tree to survey area

NAVIGATION FEATURES:
  • Roads/trails: Follow downhill (usually leads out)
  • Power lines: Follow (lead to civilization)
  • Railroad tracks: Follow (lead to stations/towns)
  • Fences: Follow (lead to property, roads)

MARKING YOUR TRAIL:
  • Prevent walking in circles
  • Help rescuers track you
  • Methods:
    - Break branches at eye level
    - Stack rocks (cairns)
    - Scratch arrows on rocks/trees
    - Leave cloth strips tied to branches

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DISTANCE ESTIMATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PACE COUNT:
  1. Measure your pace on known distance (100m)
  2. Count steps for 100m
  3. Remember your number
  4. Count paces when traveling
  5. Calculate distance traveled

AVERAGE WALKING SPEED:
  • Flat ground: 3-4 mph (5-6.5 km/h)
  • Rough terrain: 1-2 mph (1.5-3 km/h)
  • Uphill: 1 mph (1.5 km/h)

VISUAL DISTANCE (Rough estimates):
  • See person's face: <100 yards
  • See person moving: 1/2 mile
  • See large building: 2-3 miles
  • Horizon distance: √(height_in_feet × 1.5) miles

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNALING FOR RESCUE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RULE OF 3s (Universal distress signal):
  • 3 of anything = SOS/distress
  • 3 fires in triangle
  • 3 whistle blasts
  • 3 gunshots
  • 3 smoke columns

VISUAL SIGNALS:
  • FIRE/SMOKE:
    - Daytime: Smoke (green branches = white smoke)
    - Nighttime: Bright flame
    - Keep ready to light when aircraft heard
  
  • MIRROR/REFLECTIVE:
    - Can be seen 10+ miles by aircraft
    - Flash toward aircraft/searchers
    - Sweep horizon even if no one visible
  
  • GROUND SIGNALS (Make LARGE, CONTRAST):
    X = Need medical help
    I = Need medical supplies
    F = Need food and water
    → = Traveling this direction
    ∆ = Safe to land here
    
    Size: 10+ feet long, 3+ feet wide
    Use: Rocks, logs, branches, cloth
    Contrast: Dark on light ground or vice versa

AUDIO SIGNALS:
  • Whistle (carries farther than voice, less energy)
  • Banging pots/metal
  • Yelling (last resort, tires you out)

NIGHT SIGNALS:
  • Flashlight (three flashes)
  • Fire (large, bright)
  • Glow sticks (if available)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TIME ESTIMATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SUN METHOD:
  • Sunrise: East
  • Morning: Southeast
  • Noon: Due south (Northern Hemisphere)
  • Afternoon: Southwest
  • Sunset: West

HAND METHOD (Hours until sunset):
  1. Extend arm fully
  2. Stack hands between sun and horizon
  3. Each hand width ≈ 1 hour
  4. Plan accordingly

SHADOW LENGTH:
  • Shortest at noon
  • Morning: Shadow points west
  • Afternoon: Shadow points east

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NAVIGATION MISTAKES TO AVOID
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❌ Walking in circles (happens without references)
   ✓ Use distant landmarks, compass, or straight line method

❌ Rushing/panicking
   ✓ Stop, think, make rational decision

❌ Traveling at night
   ✓ Stop, make camp, wait for daylight

❌ Following every game trail
   ✓ Animals don't care about your destination

❌ Ignoring weather
   ✓ Seek shelter when conditions deteriorate

❌ Not leaving trail markers
   ✓ Mark path so you can backtrack if needed

❌ Separating from group
   ✓ Stay together (easier to find, safer, shared resources)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PRIORITIES WHEN LOST
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. STAY CALM (Panic kills)
2. SIGNAL (Make yourself findable)
3. SHELTER (Protect from elements)
4. WATER (Find and purify)
5. FIRE (Warmth, signal, purification)
6. FOOD (Lowest priority)

DECISION MATRIX:
  IF told someone your plans → STAY PUT, SIGNAL
  IF no one knows you're there → Carefully consider moving
  IF injured → STAY, SIGNAL, SHELTER
  IF weather is bad → SHELTER first, then reassess
  IF you have map/compass → Can consider moving carefully

═══════════════════════════════════════════════════════════════════
     The best navigation tool is PREVENTION: Tell someone your
     plans, bring map/compass, check weather, start early.
═══════════════════════════════════════════════════════════════════
""",

        "overview": """
╔═══════════════════════════════════════════════════════════════════╗
║           SURVIVAL PRIORITIES - QUICK REFERENCE GUIDE             ║
║              The Rule of 3s & Essential Actions                   ║
╚═══════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE RULE OF 3s - SURVIVAL TIME LIMITS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You can survive:

  🫁  3 MINUTES without air (breathing)
      → Ensure airway is clear, move to fresh air

  🥶  3 HOURS without shelter (in harsh conditions)
      → Build shelter, get out of wind/cold/heat

  💧  3 DAYS without water
      → Find, purify, and ration water carefully

  🍽️  3 WEEKS without food
      → Lowest priority; focus on other needs first

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SURVIVAL PRIORITY ORDER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. ⚡ IMMEDIATE (0-1 hour):
   □ Ensure breathing (clear airway)
   □ Stop severe bleeding (direct pressure/tourniquet)
   □ Treat for shock (lay down, elevate legs, keep warm)
   □ Get out of immediate danger
   □ Emergency shelter if cold/wet (hypothermia = 3 hours)

2. 🔴 SHORT TERM (1-24 hours):
   □ Build proper shelter (protect from elements)
   □ Start fire (warmth, purification, signaling)
   □ Find water source
   □ Create distress signals (if lost/stranded)
   □ Administer first aid for injuries

3. 🟡 MEDIUM TERM (1-7 days):
   □ Purify and store water
   □ Maintain fire
   □ Improve shelter
   □ Begin food gathering (low-effort sources first)
   □ Continue signaling for rescue
   □ Treat wounds, monitor health

4. 🟢 LONG TERM (Beyond 7 days):
   □ Establish sustainable routines
   □ Food preservation
   □ Tool making
   □ Permanent shelter improvements
   □ Maintain morale and health

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORE SKILLS SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💧 WATER:
   • Find: Follow animal trails, low ground, green vegetation
   • Purify: Boil 1 min (3 min at altitude), filter, chemical
   • Need: 3-5L per person per day (more in heat)
   • Never drink: Seawater, urine, blood, unpurified water

🔥 FIRE:
   • Materials: Tinder (fine), kindling (thumb-size), fuel (arm-size)
   • Location: Flat, clear 10ft radius, protected from wind
   • Methods: Matches, ferro rod, bow drill, flint & steel
   • Uses: Warmth, water purification, cooking, signaling

🏕️ SHELTER:
   • Location: Flat, elevated, protected from wind, near resources
   • Types: Debris hut, lean-to, A-frame, tarp shelter
   • Key: Insulate from ground, waterproof roof, small = warm
   • Avoid: Valley bottoms, ridgetops, under dead trees

🍽️ FOOD:
   • Priority: LOWEST (you can survive 3 weeks without)
   • Don't waste energy hunting if weak
   • Easy sources: Insects, fish traps, known plants
   • Cook all: Meat, fish, most plants
   • Universal Edibility Test: 24 hours per plant part

🩹 FIRST AID:
   • Severe bleeding: Direct pressure, elevate, tourniquet (last resort)
   • Broken bones: Immobilize, splint, don't straighten
   • Hypothermia: Warm gradually, dry clothes, no alcohol
   • Wounds: Clean, cover, change daily, watch for infection

🧭 NAVIGATION:
   • If lost: STAY PUT if someone knows your location
   • Find north: North Star, shadow stick, watch method
   • Signal: 3 of anything (fires, whistles, shots)
   • Mark trail: Break branches, stack rocks, tie cloth

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SURVIVAL MINDSET - THE FOUR Ps
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. STOP (Don't Panic):
   S - Sit down
   T - Think about your situation
   O - Observe surroundings
   P - Plan your actions

2. STAY POSITIVE:
   • Attitude is as important as skills
   • Small victories build morale
   • Keep routine (gives purpose)

3. STAY CALM:
   • Panic wastes energy and causes mistakes
   • Take deep breaths
   • Focus on immediate, achievable tasks

4. STAY VISIBLE:
   • Make yourself easy to find
   • Signal continuously
   • Stay in one place if rescue is coming

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ESSENTIAL GEAR (If preparing in advance)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

THE "BIG 3":
  1. Fire starter (matches, lighter, ferro rod)
  2. Knife (fixed blade, full tang)
  3. Metal container (boil water, cook)

CRITICAL ADDITIONS:
  • Water purification (tablets, filter)
  • Cordage (paracord, rope)
  • Tarp or emergency blanket
  • First aid kit
  • Whistle
  • Compass
  • Map of area

KNOW BEFORE YOU GO:
  • Tell someone your plans (route, return time)
  • Check weather forecast
  • Know terrain
  • Bring extra food, water, clothing
  • Start early, return before dark

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUICK DECISION MATRIX
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMMEDIATE THREAT?
  Cold/wet → Build shelter NOW, start fire
  Injured → Stop bleeding, stabilize, then shelter
  No water → Find water, then shelter, then fire
  Thirsty but have water → Ration, continue other tasks
  Hungry → Ignore for now, focus on shelter/water/fire

SHOULD I STAY OR MOVE?
  STAY if: Told someone location, injured, bad weather, night
  MOVE if: No one knows location, know direction, have map

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FOR DETAILED GUIDES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Use create_offline_guide tool with specific topics:

  • "water" - Finding, purifying, storing water
  • "fire" - Starting, maintaining fire
  • "shelter" - Building emergency shelters
  • "food" - Foraging, trapping, preparation
  • "first_aid" - Emergency medical care
  • "navigation" - Finding direction, signaling
  • "all" - All guides combined (for printing)

═══════════════════════════════════════════════════════════════════
            PREVENTION IS THE BEST SURVIVAL SKILL
      Learn, practice, and prepare BEFORE you need these skills
═══════════════════════════════════════════════════════════════════
"""
    }
    
    # Normalize topic to lowercase
    topic_lower = topic.lower().strip()
    
    # Handle "all" - return all guides
    if topic_lower == "all":
        all_guides = []
        guide_order = ["overview", "water", "fire", "shelter", "food", "first_aid", "navigation"]
        
        for guide_topic in guide_order:
            if guide_topic in SURVIVAL_GUIDES:
                all_guides.append(SURVIVAL_GUIDES[guide_topic])
                all_guides.append("\n" + "=" * 70 + "\n")
        
        header = """
╔═══════════════════════════════════════════════════════════════════╗
║          COMPLETE OFFLINE SURVIVAL GUIDE COLLECTION               ║
║                  Print and Keep in Emergency Kit                  ║
╚═══════════════════════════════════════════════════════════════════╝

This document contains all survival guides for offline reference.
Print double-sided, laminate if possible, store with emergency gear.

TABLE OF CONTENTS:
  1. Overview - Rule of 3s and Priorities
  2. Water - Finding, Purifying, Storing
  3. Fire - Starting, Maintaining, Safety
  4. Shelter - Building, Site Selection
  5. Food - Foraging, Trapping, Safety
  6. First Aid - Emergency Medical Care
  7. Navigation - Finding Direction, Signaling

""" + "=" * 70 + "\n"
        
        return header + "\n".join(all_guides)
    
    # Return specific guide
    if topic_lower in SURVIVAL_GUIDES:
        return SURVIVAL_GUIDES[topic_lower]
    else:
        # Topic not found - provide helpful error
        available_topics = ", ".join(sorted(SURVIVAL_GUIDES.keys()))
        return f"""Topic '{topic}' not found.

Available survival guide topics:
  • overview - Quick reference for all survival priorities
  • water - Finding, purifying, and storing water
  • fire - Starting and maintaining fire
  • shelter - Building emergency shelters
  • food - Foraging, trapping, and food safety
  • first_aid - Emergency medical care
  • navigation - Finding direction and signaling for rescue
  • all - Complete guide collection (for printing)

Example usage:
  create_offline_guide(topic="water")
  create_offline_guide(topic="all")
"""


# Export all tools as a list for the agent
ALL_TOOLS = [search_wikihow, search_wikipedia, get_weather, get_location_info, search_edible_plants, get_daylight_info, get_astronomy_info, prioritize_survival_skills, calculate_resources, track_skill, create_offline_guide]


