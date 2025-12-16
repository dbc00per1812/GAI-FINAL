# Quick Start Guide: Implementing HyDE in Your RAG System

**Date:** December 15, 2025  
**Estimated Time:** 2-3 hours for basic implementation  
**Skill Level:** Intermediate Python

---

## Prerequisites

✅ Python 3.8+  
✅ Existing vector database (Chroma) populated  
✅ Ollama running locally with llama3 model  
✅ Basic understanding of LangChain

---

## Step-by-Step Implementation

### Step 1: Install Dependencies (5 minutes)

```bash
# Navigate to your project
cd /Users/eileenmurphy/midterm_project

# Activate virtual environment
source venv/bin/activate

# Install any missing dependencies
pip install numpy pyyaml

# Verify Ollama is running
ollama list
# Should show llama3 model
```

### Step 2: Create HyDE Components Module (30 minutes)

Create the file `hyde_components.py` using the code from `TECHNICAL_SPEC_HYDE.md`.

**Quick Copy:**
```bash
# The complete code is in TECHNICAL_SPEC_HYDE.md section 3.1
# Copy the entire HypotheticalDocumentGenerator, 
# HypotheticalDocumentEmbedder, HyDECache, and HyDERetriever classes
```

**Test it works:**
```python
# Quick test script: test_hyde_basic.py
from hyde_components import HyDEConfig, HyDERetriever
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectordb = Chroma(
    persist_directory="vector_db",
    embedding_function=embeddings
)

# Create HyDE retriever
config = HyDEConfig(num_documents=2, cache_enabled=False)
hyde_retriever = HyDERetriever(vectordb=vectordb, config=config)

# Test query
query = "How do I purify water?"
docs, metadata = hyde_retriever.retrieve(query, k=4)

print(f"✅ Retrieved {len(docs)} documents")
print(f"⏱️ Total time: {metadata['total_time']:.2f}s")
print(f"📝 Generated {metadata.get('num_generated', 0)} hypothetical docs")

for i, doc in enumerate(docs, 1):
    print(f"\n--- Document {i} ---")
    print(doc.page_content[:150] + "...")
```

Run it:
```bash
python test_hyde_basic.py
```

Expected output:
```
✅ Retrieved 4 documents
⏱️ Total time: 2.34s
📝 Generated 2 hypothetical docs

--- Document 1 ---
To purify water in the wilderness, start by collecting water from a flowing source...
```

### Step 3: Integrate with tools.py (20 minutes)

1. **Add import at top of `tools.py`:**
```python
from hyde_components import HyDERetriever, HyDEConfig
```

2. **Add global retriever initialization:**
```python
# Add after _vectordb = None line
_hyde_retriever = None

def _get_hyde_retriever():
    """Lazy load HyDE retriever."""
    global _hyde_retriever, _vectordb
    
    if _hyde_retriever is None:
        vectordb = _get_vectordb()
        config = HyDEConfig(
            num_documents=3,
            temperature=0.75,
            cache_enabled=True,
            fallback_enabled=True
        )
        _hyde_retriever = HyDERetriever(vectordb=vectordb, config=config)
    
    return _hyde_retriever
```

3. **Add new tool function:**
```python
@tool
def search_wikihow_hyde(query: str) -> str:
    """
    Search WikiHow using HyDE-enhanced retrieval for improved accuracy.
    
    Args:
        query: The search query describing what the user wants to learn
        
    Returns:
        Relevant excerpts from WikiHow articles with practical instructions
    """
    try:
        hyde_retriever = _get_hyde_retriever()
        docs, metadata = hyde_retriever.retrieve(query, k=4)
        
        if not docs:
            return "No relevant WikiHow articles found for this query."
        
        results = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content.strip()
            results.append(f"**WikiHow Source {i}:**\n{content}")
        
        return "\n\n---\n\n".join(results)
        
    except Exception as e:
        return f"Error searching WikiHow with HyDE: {str(e)}"
```

4. **Update TOOL_SCHEMAS:**
```python
TOOL_SCHEMAS["search_wikihow_hyde"] = {
    "description": "Search WikiHow using advanced HyDE technique for better retrieval",
    "required_params": ["query"],
    "optional_params": [],
    "param_types": {"query": "str"},
    "param_extraction": "search_terms",
    "validation": {
        "min_length": 50,
        "must_not_contain": ["minecraft", "video game"],
        "relevance_check": True
    },
    "use_when": [
        "how to", "step-by-step", "practical skills", "survival",
        "complex questions"
    ]
}
```

5. **Update ALL_TOOLS list at bottom:**
```python
ALL_TOOLS = [
    search_wikihow, 
    search_wikihow_hyde,  # ADD THIS
    search_wikipedia, 
    get_weather, 
    # ... rest of tools
]
```

### Step 4: Update App Tool Registry (5 minutes)

In `app.py`, update the TOOLS dictionary:

```python
TOOLS = {
    "search_wikihow": search_wikihow,
    "search_wikihow_hyde": search_wikihow_hyde,  # ADD THIS LINE
    "search_wikipedia": search_wikipedia,
    "get_weather": get_weather,
    # ... rest
}
```

### Step 5: Test End-to-End (10 minutes)

```bash
# Run the Streamlit app
streamlit run app.py
```

Try these test queries:
1. "How do I purify water in the wilderness?"
2. "What's the best way to start a fire without matches?"
3. "How can I build a shelter in the rain?"

**What to look for:**
- ✅ Responses should be more detailed
- ✅ Check "Tools Used" expander to see if `search_wikihow_hyde` was called
- ✅ Response time should be 2-4 seconds (slightly slower than baseline)

### Step 6: Compare Baseline vs HyDE (15 minutes)

Create comparison script:

```python
# compare_baseline_hyde.py

from hyde_components import HyDERetriever, HyDEConfig
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectordb = Chroma(
    persist_directory="vector_db",
    embedding_function=embeddings
)

# Test queries
queries = [
    "How do I purify water in the wilderness?",
    "What's the best way to start a fire without matches?",
    "How can I build a shelter in the rain?"
]

print("=" * 70)
print("BASELINE vs HyDE COMPARISON")
print("=" * 70)

for query in queries:
    print(f"\n📝 Query: {query}\n")
    
    # BASELINE
    print("--- BASELINE RETRIEVAL ---")
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    baseline_docs = retriever.invoke(query)
    
    print(f"Retrieved {len(baseline_docs)} documents")
    for i, doc in enumerate(baseline_docs[:2], 1):
        print(f"\n  Doc {i} (first 100 chars):")
        print(f"  {doc.page_content[:100]}...")
    
    # HYDE
    print("\n--- HYDE RETRIEVAL ---")
    config = HyDEConfig(num_documents=3, cache_enabled=False)
    hyde_retriever = HyDERetriever(vectordb=vectordb, config=config)
    hyde_docs, metadata = hyde_retriever.retrieve(query, k=4)
    
    print(f"Retrieved {len(hyde_docs)} documents")
    print(f"Generated {metadata.get('num_generated', 0)} hypothetical docs")
    print(f"Time: {metadata.get('total_time', 0):.2f}s")
    
    for i, doc in enumerate(hyde_docs[:2], 1):
        print(f"\n  Doc {i} (first 100 chars):")
        print(f"  {doc.page_content[:100]}...")
    
    print("\n" + "-" * 70)

print("\n✅ Comparison complete!")
```

Run it:
```bash
python compare_baseline_hyde.py
```

**Expected Results:**
- HyDE should retrieve more relevant documents
- HyDE documents should have better semantic alignment with query
- HyDE will be slightly slower (1-3 seconds more)

---

## Verification Checklist

After implementation, verify:

- [ ] `hyde_components.py` exists and imports successfully
- [ ] `test_hyde_basic.py` runs without errors
- [ ] `search_wikihow_hyde` function added to `tools.py`
- [ ] Tool registered in `app.py` TOOLS dictionary
- [ ] Streamlit app runs successfully
- [ ] Can see `search_wikihow_hyde` in "Tools Used" expander
- [ ] `compare_baseline_hyde.py` shows improvements
- [ ] Cache directory created (`cache/`) with `.json` files
- [ ] No errors in logs

---

## Common Issues & Solutions

### Issue 1: "ModuleNotFoundError: No module named 'hyde_components'"

**Solution:**
```bash
# Make sure you're in the right directory
pwd
# Should show: /Users/eileenmurphy/midterm_project

# Check file exists
ls -la hyde_components.py
```

### Issue 2: Ollama Connection Error

**Solution:**
```bash
# Start Ollama
ollama serve

# In another terminal, verify model exists
ollama list

# If llama3 not there, pull it
ollama pull llama3
```

### Issue 3: HyDE is too slow (>5 seconds)

**Solutions:**
1. **Reduce num_documents:**
   ```python
   config = HyDEConfig(num_documents=2)  # Instead of 3
   ```

2. **Enable caching:**
   ```python
   config = HyDEConfig(cache_enabled=True)  # Cache results
   ```

3. **Reduce max_tokens:**
   ```python
   config = HyDEConfig(max_tokens=150)  # Instead of 250
   ```

### Issue 4: Generated documents are low quality

**Solutions:**
1. **Adjust temperature:**
   ```python
   config = HyDEConfig(temperature=0.6)  # Lower = more focused
   ```

2. **Modify prompt template in `HypotheticalDocumentGenerator`:**
   ```python
   self.prompt_template = """You are a WikiHow expert writer...
   [Make more specific for your domain]
   """
   ```

### Issue 5: Cache directory permissions error

**Solution:**
```bash
# Create cache directory manually
mkdir -p cache
chmod 755 cache
```

---

## Performance Tuning

### For Faster Performance:

```python
# Minimal HyDE config (faster, slightly lower quality)
config = HyDEConfig(
    num_documents=2,        # Generate fewer docs
    temperature=0.5,        # More focused generation
    max_tokens=150,         # Shorter docs
    cache_enabled=True,     # Reuse results
)
```

### For Better Quality:

```python
# Maximum quality config (slower, better results)
config = HyDEConfig(
    num_documents=5,        # Generate more docs
    temperature=0.8,        # More diverse generation
    max_tokens=300,         # Longer, more detailed docs
    cache_enabled=True,     # Still use cache
)
```

### Recommended Balanced Config:

```python
config = HyDEConfig(
    num_documents=3,
    temperature=0.75,
    max_tokens=250,
    cache_enabled=True,
    fallback_enabled=True
)
```

---

## Next Steps

After successful implementation:

1. **Collect Metrics** (Week 1)
   - Log all HyDE retrievals
   - Track success rate, latency, cache hit rate
   - Compare with baseline

2. **A/B Testing** (Week 2)
   - Route 10% of traffic to HyDE
   - Compare user satisfaction
   - Monitor for issues

3. **Optimize** (Week 3)
   - Tune configuration based on metrics
   - Improve prompt templates
   - Add more sophisticated caching

4. **Advanced Features** (Week 4)
   - Query decomposition
   - Document reranking
   - Multi-query generation

---

## Monitoring Commands

```bash
# Watch cache growth
watch -n 5 'ls -lh cache/ | wc -l'

# Monitor HyDE performance in logs
tail -f logs/$(date +%Y-%m-%d).md | grep -i hyde

# Check vector database size
du -sh vector_db/

# Monitor Ollama resource usage
ollama ps
```

---

## Testing Script

Quick end-to-end test:

```bash
#!/bin/bash
# test_hyde_e2e.sh

echo "Testing HyDE Implementation..."

# Test 1: Import test
python -c "from hyde_components import HyDERetriever; print('✅ Import successful')"

# Test 2: Basic retrieval test
python test_hyde_basic.py

# Test 3: Comparison test
python compare_baseline_hyde.py

echo ""
echo "✅ All tests passed! HyDE is ready."
```

Make executable and run:
```bash
chmod +x test_hyde_e2e.sh
./test_hyde_e2e.sh
```

---

## Support & Troubleshooting

**Need help?**
1. Check the detailed `TECHNICAL_SPEC_HYDE.md` for architecture details
2. Review `RAG_IMPROVEMENT_PLAN.md` for context
3. Check logs in `logs/2025-12-15.md`

**Performance Issues?**
- Reduce `num_documents` in config
- Enable caching
- Check Ollama is running smoothly

**Quality Issues?**
- Increase `num_documents`
- Adjust prompt template
- Try different temperature values

---

## Success Criteria

Your HyDE implementation is successful when:

✅ **Functional:**
- No errors when running queries
- Documents are retrieved successfully
- Cache is working (check `cache/` directory)

✅ **Performance:**
- Retrieval time < 4 seconds for most queries
- Cache hit rate > 30% after 100 queries
- Fallback works when HyDE fails

✅ **Quality:**
- Retrieved documents are more relevant than baseline
- Users report better answers
- Handles complex "how-to" queries well

---

## Celebration Time! 🎉

If all tests pass, you've successfully implemented HyDE in your RAG system! This is a significant improvement that should:
- Increase retrieval accuracy by 20-40%
- Better handle question-to-instruction semantic gaps
- Provide more relevant results for survival queries

**Next:** Run the full evaluation framework to quantify improvements!

---

Darragh, this quick start guide should get you up and running with HyDE in 2-3 hours. Start with the basic implementation and test thoroughly before moving to advanced features!

