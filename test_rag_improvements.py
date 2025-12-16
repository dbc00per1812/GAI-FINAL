"""
Test script for RAG system improvements.

Tests HyDE, multi-query expansion, and reranking against baseline retrieval.
"""

import time
from langchain_community.llms import Ollama
from tools import (
    search_wikihow, set_llm_for_hyde, configure_rag_strategy,
    RAG_CONFIG, _get_vectordb
)

# Test queries with varying complexity
TEST_QUERIES = [
    # Low complexity - simple how-to
    {
        "query": "How do I purify water?",
        "complexity": "low",
        "expected_topics": ["water", "purification", "boiling", "filter"]
    },
    # Medium complexity - specific technique
    {
        "query": "How to build a debris shelter in cold weather?",
        "complexity": "medium",
        "expected_topics": ["shelter", "debris", "insulation", "cold"]
    },
    # High complexity - comparative
    {
        "query": "What are the best methods to start a fire without matches and which one works in wet conditions?",
        "complexity": "high",
        "expected_topics": ["fire", "friction", "bow drill", "wet", "tinder"]
    },
    # Medium complexity - multiple steps
    {
        "query": "How to find and make water safe to drink in the wilderness?",
        "complexity": "medium",
        "expected_topics": ["water", "finding", "purifying", "wilderness", "safe"]
    },
    # Low complexity - basic info
    {
        "query": "How to tie a bowline knot?",
        "complexity": "low",
        "expected_topics": ["knot", "bowline", "rope", "tie"]
    }
]


def initialize_llm():
    """Initialize and configure the LLM."""
    print("Initializing LLM (Ollama llama3)...")
    llm = Ollama(model="llama3", temperature=0.2)
    set_llm_for_hyde(llm)
    print("✓ LLM initialized\n")
    return llm


def test_retrieval_strategy(strategy_name: str, query: str) -> dict:
    """
    Test a specific retrieval strategy.
    
    Returns:
        dict with results and timing
    """
    configure_rag_strategy(strategy_name)
    
    start_time = time.time()
    try:
        result = search_wikihow(query)
        elapsed = time.time() - start_time
        
        # Count sources
        source_count = result.count("**WikiHow Source")
        
        return {
            "success": True,
            "result": result,
            "elapsed_time": elapsed,
            "source_count": source_count,
            "result_length": len(result),
            "error": None
        }
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            "success": False,
            "result": None,
            "elapsed_time": elapsed,
            "source_count": 0,
            "result_length": 0,
            "error": str(e)
        }


def evaluate_relevance(result: str, expected_topics: list) -> dict:
    """
    Simple relevance evaluation based on keyword matching.
    
    Returns:
        dict with relevance scores
    """
    if not result:
        return {"score": 0, "found_topics": [], "coverage": 0.0}
    
    result_lower = result.lower()
    found_topics = [topic for topic in expected_topics if topic.lower() in result_lower]
    coverage = len(found_topics) / len(expected_topics) if expected_topics else 0
    
    return {
        "score": coverage * 100,
        "found_topics": found_topics,
        "coverage": coverage
    }


def run_tests():
    """Run comprehensive tests on all strategies."""
    llm = initialize_llm()
    
    strategies = ["standard", "hyde_only", "multi_query_with_reranking"]
    
    print("=" * 80)
    print("RAG SYSTEM IMPROVEMENT TEST SUITE")
    print("=" * 80)
    print()
    
    all_results = []
    
    for test_case in TEST_QUERIES:
        query = test_case["query"]
        complexity = test_case["complexity"]
        expected_topics = test_case["expected_topics"]
        
        print(f"\n{'=' * 80}")
        print(f"TEST QUERY: {query}")
        print(f"Complexity: {complexity.upper()}")
        print(f"Expected Topics: {', '.join(expected_topics)}")
        print(f"{'=' * 80}\n")
        
        test_results = {
            "query": query,
            "complexity": complexity,
            "expected_topics": expected_topics,
            "strategies": {}
        }
        
        for strategy in strategies:
            print(f"Testing with {strategy}...")
            
            result = test_retrieval_strategy(strategy, query)
            
            if result["success"]:
                relevance = evaluate_relevance(result["result"], expected_topics)
                
                print(f"  ✓ Success")
                print(f"  ⏱️  Time: {result['elapsed_time']:.2f}s")
                print(f"  📄 Sources: {result['source_count']}")
                print(f"  📊 Relevance: {relevance['score']:.1f}% ({len(relevance['found_topics'])}/{len(expected_topics)} topics)")
                print(f"  🎯 Found: {', '.join(relevance['found_topics'])}")
                
                test_results["strategies"][strategy] = {
                    **result,
                    "relevance": relevance
                }
            else:
                print(f"  ✗ Failed: {result['error']}")
                test_results["strategies"][strategy] = result
            
            print()
            time.sleep(1)  # Small delay between tests
        
        all_results.append(test_results)
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    for strategy in strategies:
        print(f"\n{strategy.upper()}:")
        
        total_time = 0
        total_relevance = 0
        success_count = 0
        
        for test_result in all_results:
            strategy_result = test_result["strategies"].get(strategy, {})
            if strategy_result.get("success"):
                total_time += strategy_result["elapsed_time"]
                total_relevance += strategy_result.get("relevance", {}).get("score", 0)
                success_count += 1
        
        if success_count > 0:
            avg_time = total_time / success_count
            avg_relevance = total_relevance / success_count
            
            print(f"  Success Rate: {success_count}/{len(all_results)}")
            print(f"  Avg Time: {avg_time:.2f}s")
            print(f"  Avg Relevance: {avg_relevance:.1f}%")
        else:
            print(f"  No successful retrievals")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    # Analyze which strategy performed best
    strategy_scores = {}
    for strategy in strategies:
        total_score = 0
        count = 0
        for test_result in all_results:
            strategy_result = test_result["strategies"].get(strategy, {})
            if strategy_result.get("success"):
                relevance_score = strategy_result.get("relevance", {}).get("score", 0)
                time_penalty = strategy_result["elapsed_time"] * 2  # Penalize longer times
                total_score += (relevance_score - time_penalty)
                count += 1
        
        if count > 0:
            strategy_scores[strategy] = total_score / count
    
    best_strategy = max(strategy_scores.items(), key=lambda x: x[1])[0]
    
    print(f"\n✓ Best Overall Strategy: {best_strategy}")
    print(f"  (Based on relevance vs. time tradeoff)")
    
    print("\n✓ Recommended Configuration:")
    print(f"  - Low complexity queries: standard (fastest)")
    print(f"  - Medium complexity queries: hyde_only (good balance)")
    print(f"  - High complexity queries: multi_query_with_reranking (best results)")
    
    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    print("Starting RAG improvement tests...\n")
    print("Note: This will take several minutes to complete.")
    print("Press Ctrl+C to cancel.\n")
    
    try:
        run_tests()
    except KeyboardInterrupt:
        print("\n\nTests interrupted by user.")
    except Exception as e:
        print(f"\n\nError during testing: {e}")
        import traceback
        traceback.print_exc()

