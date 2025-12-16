# RAG System Improvement Plan
## Based on HyDE & CLaRa Techniques

**Date:** December 15, 2025  
**Goal:** Enhance the WikiHow RAG search system with advanced retrieval techniques

---

## Executive Summary

This plan outlines improvements to the current RAG system based on two cutting-edge techniques:
1. **HyDE (Hypothetical Document Embeddings)** - Query enhancement through hypothetical document generation
2. **CLaRa (Continuous Latent Reasoning)** - End-to-end retrieval-generation alignment

---

## Current System Analysis

### Existing Architecture
```
User Query → Direct Embedding → Vector Search (k=4) → Return Documents
```

**Components:**
- Vector Store: Chroma
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Simple retriever with k=4 documents
- No query enhancement or reranking

**Limitations:**
1. **Semantic Gap:** User queries (questions) vs. document content (instructions) have different embedding characteristics
2. **Single-shot Retrieval:** No query expansion or multiple perspectives
3. **No Reranking:** Top-k results are not refined based on relevance
4. **Domain Mismatch:** WikiHow articles may differ from typical training data

---

## Phase 1: HyDE Implementation (HIGH PRIORITY)

### 1.1 Core HyDE Pipeline

**Objective:** Generate hypothetical WikiHow-style documents from queries to improve retrieval

**Architecture:**
```
User Query 
  → Prompt Builder (Generate Hypothetical Document)
  → LLM Generator (Ollama/llama3)
  → Multiple Hypothetical Documents (n=3-5)
  → Document Embedder
  → Average Embeddings
  → Vector Search with HyDE Embedding
  → Retrieve Real Documents
```

**Key Components:**

1. **HyDE Prompt Template**
   ```
   Template: "Given this question, write a brief WikiHow-style article that would answer it:
   Question: {query}
   
   Write a practical, step-by-step response as if it were from WikiHow:"
   ```

2. **Multi-Document Generation**
   - Generate 3-5 hypothetical documents per query
   - Use temperature=0.7-0.8 for diversity
   - Max tokens: 200-300 per document

3. **Embedding Averaging**
   - Embed each hypothetical document
   - Average embeddings to create a single query vector
   - This captures multiple semantic perspectives

4. **Integration Point**
   - Modify `search_wikihow()` function in `tools.py`
   - Add `search_wikihow_hyde()` variant
   - Compare performance with A/B testing

### 1.2 Implementation Steps

**Step 1: Create HyDE Component Module**
- File: `hyde_components.py`
- Classes:
  - `HypotheticalDocumentGenerator` - Generates hypothetical docs
  - `HypotheticalDocumentEmbedder` - Embeds and averages
  - `HyDERetriever` - Orchestrates the full pipeline

**Step 2: Modify Vector Search**
- Add `search_with_hyde_embedding()` method
- Accept pre-computed embeddings instead of raw query text
- Maintain backward compatibility

**Step 3: Update Tool Function**
- Add `use_hyde` parameter to `search_wikihow()`
- Create separate validation schema for HyDE search
- Log performance metrics (retrieval time, doc relevance)

**Step 4: Prompt Engineering**
- Create domain-specific prompts for WikiHow-style content
- Test variations:
  - Instructional style
  - Q&A style  
  - Direct answer style
- Select best performing template

### 1.3 Expected Benefits

- **30-50% improvement** in retrieval recall for domain-specific queries
- Better handling of questions vs. instructional content mismatch
- More robust to query phrasing variations
- Particularly effective for survival/practical skill queries

---

## Phase 2: Query Enhancement (MEDIUM PRIORITY)

### 2.1 Multi-Query Generation

**Objective:** Generate multiple query variations to capture different aspects

**Technique:**
```
Original Query: "How do I purify water?"
  → Query Variations:
    1. "Water purification methods"
    2. "Making water safe to drink"
    3. "Filtering contaminated water"
    4. "Boiling water for safety"
```

**Implementation:**
- Generate 2-3 query variations
- Retrieve documents for each variation
- Merge and deduplicate results
- Rerank combined results

### 2.2 Query Decomposition

**For Complex Queries:**
```
"How do I purify water and start a fire in the wilderness?"
  → Sub-queries:
    1. "Water purification wilderness"
    2. "Starting fire without matches"
```

**Benefits:**
- Better handling of multi-intent queries
- More comprehensive results
- Improved orchestrator planning

---

## Phase 3: Reranking & Filtering (MEDIUM PRIORITY)

### 3.1 Two-Stage Retrieval

**Architecture:**
```
Stage 1: Broad Retrieval (k=20)
  ↓
Stage 2: LLM-based Reranking (select top k=4)
```

**Reranking Criteria:**
1. Relevance to original query
2. Practical actionability
3. Safety considerations
4. Completeness of instructions

### 3.2 Contextual Reranking

**Use LLM to score each document:**
```python
def rerank_documents(query, documents, llm):
    prompt = f"""Rate the relevance of this document to the query on a scale of 1-10:
    Query: {query}
    Document: {document}
    
    Score (1-10):"""
    
    scores = [llm.invoke(prompt) for doc in documents]
    return sorted(zip(scores, documents), reverse=True)
```

---

## Phase 4: CLaRa-Inspired Improvements (ADVANCED)

### 4.1 Embedding Compression

**Objective:** Create semantically rich compressed document representations

**Approach:**
1. Train a compression layer on top of existing embeddings
2. Fine-tune embeddings on WikiHow-specific content
3. Use contrastive learning for query-document alignment

### 4.2 End-to-End Training (Future Work)

**Long-term Goal:**
- Joint optimization of retriever and generator
- Custom loss function that measures answer quality
- Fine-tune on survival/practical skill QA pairs

**Challenges:**
- Requires labeled training data
- Computational overhead
- Model complexity

---

## Implementation Roadmap

### Week 1: HyDE Core Implementation
- [ ] Create `hyde_components.py` module
- [ ] Implement `HypotheticalDocumentGenerator`
- [ ] Implement `HypotheticalDocumentEmbedder`
- [ ] Unit tests for HyDE components

### Week 2: Integration & Testing
- [ ] Integrate HyDE into `search_wikihow()`
- [ ] Add orchestrator support for HyDE
- [ ] Create evaluation dataset (20-30 test queries)
- [ ] A/B testing: baseline vs. HyDE

### Week 3: Query Enhancement
- [ ] Implement multi-query generation
- [ ] Add query decomposition logic
- [ ] Update orchestrator to handle complex queries

### Week 4: Reranking & Optimization
- [ ] Implement two-stage retrieval
- [ ] Add LLM-based reranking
- [ ] Performance optimization
- [ ] Documentation and logging

---

## Success Metrics

### Quantitative Metrics
1. **Retrieval Recall@k:** % of relevant docs in top-k results
2. **Mean Reciprocal Rank (MRR):** Position of first relevant doc
3. **Response Time:** End-to-end latency
4. **User Satisfaction:** Thumbs up/down on responses

### Qualitative Metrics
1. **Answer Completeness:** Does response fully address query?
2. **Practical Actionability:** Can user follow instructions?
3. **Safety Accuracy:** Are safety warnings correct?

### Target Improvements
- **Recall@4:** Increase from ~60% to 80%+
- **MRR:** Increase from ~0.7 to 0.85+
- **Latency:** Keep under 3 seconds with HyDE

---

## Technical Considerations

### 1. LLM Selection for HyDE
- **Current:** Ollama llama3 (local)
- **Pros:** Free, private, fast
- **Cons:** Quality may vary
- **Alternative:** Use OpenAI for HyDE generation only

### 2. Caching Strategy
- Cache hypothetical documents for common queries
- Store embeddings in Redis/SQLite
- TTL: 24 hours

### 3. Fallback Strategy
- If HyDE generation fails → fall back to standard retrieval
- If generation takes >2s → use cached results or baseline
- Monitor failure rates

### 4. Resource Requirements
- **CPU:** 2-3x current load (for LLM generation)
- **Memory:** +500MB for embedding cache
- **Storage:** +100MB for cached hypothetical docs

---

## Code Architecture

### New Files
```
/midterm_project/
├── hyde_components.py          # HyDE implementation
├── query_enhancer.py           # Query expansion/decomposition
├── reranker.py                 # Document reranking logic
├── evaluation/
│   ├── test_queries.json       # Evaluation dataset
│   ├── run_evaluation.py       # Evaluation script
│   └── metrics.py              # Metric calculations
├── cache/
│   └── hyde_cache.db           # SQLite cache for HyDE
└── configs/
    └── hyde_config.yaml        # HyDE configuration
```

### Modified Files
```
tools.py                        # Add HyDE support to search_wikihow()
orchestrator.py                 # Add HyDE awareness
app.py                          # UI for HyDE toggle (optional)
```

---

## Risk Mitigation

### Risk 1: Increased Latency
- **Impact:** User experience degradation
- **Mitigation:** Caching, async generation, fallback to baseline
- **Monitoring:** Track p95/p99 latency

### Risk 2: Quality Degradation
- **Impact:** Hypothetical docs mislead retrieval
- **Mitigation:** A/B testing, gradual rollout, quality thresholds
- **Monitoring:** User feedback, answer quality scores

### Risk 3: Resource Constraints
- **Impact:** System slowdown or crashes
- **Mitigation:** Rate limiting, resource monitoring, scaling strategy
- **Monitoring:** CPU/memory usage, queue depth

---

## Next Steps

1. **Review & Approve Plan** ✓
2. **Set Up Evaluation Framework** (Day 1)
3. **Implement HyDE Core** (Days 2-3)
4. **Integration Testing** (Day 4)
5. **A/B Testing** (Day 5)
6. **Iterate Based on Results** (Days 6-7)

---

## References

1. **HyDE Paper:** "Precise Zero-Shot Dense Retrieval without Relevance Labels" (arXiv:2212.10496)
2. **CLaRa Paper:** "CLaRa: Bridging Retrieval and Generation with Continuous Latent Reasoning" (arXiv:2511.18659)
3. **Haystack HyDE Docs:** https://docs.haystack.deepset.ai/docs/hypothetical-document-embeddings-hyde
4. **Current System:** `/Users/eileenmurphy/midterm_project/`

---

## Questions for Consideration

1. **OpenAI vs. Ollama for HyDE?** 
   - Trade-off: Quality vs. Cost/Privacy
   
2. **How many hypothetical documents?**
   - Recommendation: Start with 3, evaluate up to 5

3. **Should we cache at query level or embedding level?**
   - Recommendation: Query level with fuzzy matching

4. **Gradual rollout strategy?**
   - Recommendation: A/B test with 10% traffic first

5. **CLaRa implementation timeline?**
   - Recommendation: Phase 2 (Q1 2026) after HyDE validation

---

**End of Plan**

Darragh, this comprehensive plan outlines a production-ready approach to significantly improving your RAG system using HyDE and CLaRa principles. The focus is on practical, measurable improvements with clear success metrics.

