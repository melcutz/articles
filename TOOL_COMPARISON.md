# Knowledge Graph Tools - Quick Reference

## Tool Comparison Matrix

| Tool | Primary Use Case | Key Strength | Best For | Learning Curve | Maturity |
|------|-----------------|--------------|----------|----------------|----------|
| **FalkorDB GraphRAG SDK** | Production GraphRAG | Performance + proven hallucination reduction | Performance-critical enterprise deployments | Medium | Production |
| **Cognee** | Agentic AI memory | Unified cognitive memory layer | AI agents needing persistent context | Low-Medium | Production |
| **AutoSchemaKG** | Schema discovery | Automatic schema learning | Exploratory analysis, dynamic domains | High | Research/Emerging |
| **Microsoft GraphRAG** | Community-based queries | Global query patterns | Abstract reasoning, thematic analysis | Medium-High | Production |
| **LightRAG** | Cost-efficient RAG | 10x token reduction | Budget-conscious deployments | Low-Medium | Production |

## When to Use Each Tool

### FalkorDB GraphRAG SDK
```
Use When:
✓ Production deployment with performance requirements
✓ Need proven hallucination reduction (90%)
✓ Sub-50ms query latency required
✓ Want native vector + graph in one database
✓ Enterprise-grade reliability needed

Skip When:
✗ Just prototyping/learning
✗ Don't need graph-specific features
✗ Budget extremely constrained for initial investment
```

### Cognee
```
Use When:
✓ Building AI agents with memory
✓ Need persistent context across sessions
✓ Want modular, composable pipeline
✓ Incremental learning is important
✓ Multiple backend flexibility desired

Skip When:
✗ Simple one-off queries sufficient
✗ Don't need agentic patterns
✗ Batch processing only (no continuous learning)
```

### AutoSchemaKG
```
Use When:
✓ Domain is poorly understood
✓ Schema will evolve frequently
✓ Want to discover hidden patterns
✓ Have computational budget for validation
✓ Research or exploratory work

Skip When:
✗ Schema is well-defined and stable
✗ Need deterministic, fast extraction
✗ Limited computational resources
✗ Production deadline is tight
```

## Architecture Decision Tree

```
START: Need to build a knowledge graph?
│
├─ Do you have a clear, stable schema?
│  │
│  ├─ YES: Use FalkorDB or Cognee
│  │       │
│  │       ├─ Need max performance? → FalkorDB
│  │       └─ Building AI agents? → Cognee
│  │
│  └─ NO: Consider AutoSchemaKG
│           │
│           ├─ Research/exploration? → AutoSchemaKG
│           └─ Production needed soon? → Start with Cognee (flexible)
│
└─ Are costs a major constraint?
   │
   ├─ YES: Start with LightRAG
   │       Then add FalkorDB when scaling
   │
   └─ NO: Go directly to FalkorDB
          (Best long-term value)
```

## Integration Patterns

### Pattern 1: FalkorDB + Microsoft GraphRAG
```python
# Best for: Global + local query patterns
# Complexity: Medium
# Performance: Excellent

from graphrag_sdk import KnowledgeGraph
from microsoft.graphrag import CommunityDetection

# FalkorDB for storage + fast queries
kg = KnowledgeGraph(name="production")

# Microsoft GraphRAG for community detection
communities = CommunityDetection(kg).detect()
```

### Pattern 2: Cognee + FalkorDB Backend
```python
# Best for: AI agents with persistent memory
# Complexity: Low
# Performance: Excellent

import cognee

# Cognee abstracts complexity
cognee.config.set_graph_database_provider("falkordb")
await cognee.add(documents)
await cognee.cognify()

# Unified memory interface
results = await cognee.search(query, search_type="hybrid")
```

### Pattern 3: AutoSchemaKG + Fine-tuned Extraction
```python
# Best for: Domain-specific, evolving schemas
# Complexity: High
# Performance: Accuracy-focused

from autoschemakg import SchemaDiscovery

# Discover schema from data
schema = SchemaDiscovery(corpus).learn_schema()

# Fine-tune extractor on discovered schema
fine_tuned_model = train_on_schema(schema, labeled_data)

# Extract with high accuracy
kg = build_graph(documents, fine_tuned_model, schema)
```

## Performance Characteristics

| Metric | FalkorDB | Cognee | AutoSchemaKG | Vector RAG |
|--------|----------|---------|--------------|------------|
| Query Latency | <50ms | 100-200ms | N/A (construction) | 50-100ms |
| Hallucination Rate | 2-3% | 5-8% | 5-10% | 18-25% |
| Token Efficiency | 65% reduction | 50% reduction | Varies | Baseline |
| Setup Complexity | Medium | Low | High | Low |
| Operational Cost | Low | Medium | High | Medium |

## Cost Breakdown (10K documents, 10K queries/month)

### FalkorDB GraphRAG
```
Setup: $150-200 (one-time)
  - Document processing: $80-100
  - Community detection: $70-100

Monthly: $650-750
  - Storage: $50-100
  - Query execution: $600-650
  
Annual: ~$8,000
ROI: Typically 300-400% in year 1
```

### Cognee
```
Setup: $100-150 (one-time)
  - Document ingestion: $100-150
  - Automatic configuration

Monthly: $800-900
  - Storage: $100-150
  - Memory operations: $700-750
  
Annual: ~$10,000
ROI: Varies by use case (agent complexity)
```

### Traditional Vector RAG (Baseline)
```
Setup: $50-75 (one-time)
  - Embedding generation: $50-75

Monthly: $1,800-2,200
  - Vector storage: $200-300
  - Query execution: $1,600-1,900
  
Annual: ~$22,000
ROI: Baseline (0%)
```

## GitHub Links

- **FalkorDB GraphRAG SDK**: https://github.com/FalkorDB/GraphRAG-SDK
- **Cognee**: https://github.com/topoteretes/cognee/tree/main
- **AutoSchemaKG**: https://github.com/HKUST-KnowComp/AutoSchemaKG
- **Microsoft GraphRAG**: https://github.com/microsoft/graphrag

## Quick Start Commands

### FalkorDB
```bash
# Install
pip install graphrag-sdk

# Basic usage
from graphrag_sdk import KnowledgeGraph
kg = KnowledgeGraph(name="my_kg")
kg.process_text("Your document content...")
results = kg.query("What are the main entities?")
```

### Cognee
```bash
# Install
pip install cognee

# Basic usage
import cognee
await cognee.add("path/to/documents")
await cognee.cognify()
results = await cognee.search("your query")
```

### AutoSchemaKG
```bash
# Install
pip install autoschemakg

# Basic usage
from autoschemakg import SchemaDiscovery
discovery = SchemaDiscovery(documents)
schema = discovery.learn_schema()
```

## Decision Checklist

Before choosing, answer these questions:

- [ ] What's my query volume? (< 1K, 1-10K, > 10K per month)
- [ ] Do I need sub-100ms latency?
- [ ] Is hallucination reduction critical? (regulated industry?)
- [ ] Am I building agents or one-off queries?
- [ ] Is my schema stable or evolving?
- [ ] What's my computational budget?
- [ ] Do I need production-ready today or learning/research?
- [ ] Will I scale beyond 10K documents?

**High-level guidance**:
- Most production use cases → **FalkorDB**
- AI agents with memory → **Cognee**
- Research/exploration → **AutoSchemaKG**
- Budget-constrained proof-of-concept → **LightRAG**
