# From LLMs to Knowledge Graphs: Building Production-Ready Graph Systems in 2025

In my previous article, I introduced the conceptual foundation of taxonomies, ontologies, and knowledge graphs—explaining how these systems form a continuum of increasing semantic richness. We explored how taxonomies provide hierarchical classification, ontologies add formal logic and relationships, and knowledge graphs operationalize these structures with real data.

But here's where theory meets reality: **how do you actually build a knowledge graph at enterprise scale?**

The answer has transformed dramatically in the past 18 months. What once required specialized NLP expertise, months of manual annotation, and expensive infrastructure can now be accomplished in days using large language models. The knowledge graph construction landscape reached production maturity in 2024-2025, with organizations achieving **300-320% ROI** and measurable business impact across finance, healthcare, and manufacturing.

This article dives into the technical mechanics: the tools, approaches, and architectural patterns that enable you to extract structured knowledge from unstructured text and build production-ready knowledge graphs.

## The Evolution: From Rule-Based Extraction to LLM-Powered Construction

### Traditional Information Extraction: The Multi-Stage Pipeline

Before LLMs transformed the landscape, building a knowledge graph from unstructured text required a complex, multi-stage information extraction pipeline:

1. **Data Preprocessing**: Clean and normalize input text
2. **Entity Extraction (NER)**: Train specialized models using Conditional Random Fields or deep learning to identify entities
3. **Relationship Extraction (RE)**: The most challenging stage—analyze syntax, semantics, and context to determine relationships between entities
4. **Graph Construction**: Map extracted (Entity, Relation, Entity) tuples into the graph database
5. **Graph Enrichment**: Integrate data from multiple sources

This traditional approach had a critical bottleneck: **it required large, accurately labeled training datasets**. In specialized domains like healthcare or legal, creating these labeled corpora was prohibitively expensive. This "knowledge acquisition bottleneck" limited knowledge graph construction to well-funded organizations with extensive data science teams.

### The LLM Revolution: Extraction as Generation

Large language models fundamentally changed the economics and accessibility of knowledge graph construction by **reframing information extraction as a generative task**.

Instead of training specialized NER and RE models, you can now:
1. Chunk your documents into manageable segments
2. Prompt an LLM with a few examples (few-shot learning)
3. Ask it to output structured triples: `(subject, predicate, object)`

The key insight: LLMs already understand language structure, entity types, and common relationships from their training. You don't need to build specialized models from scratch—you need to teach the LLM your specific schema and let it extract accordingly.

**The performance is remarkable.** Few-shot prompting with GPT-4 or Claude achieves accuracy roughly equivalent to—and sometimes superior to—fully supervised traditional models, but without requiring thousands of labeled training examples.

## The Production-Ready Toolkit: Five Paths to Knowledge Graph Construction

Let's examine the mature options available today, from no-code platforms to fine-tuned extractors.

### 1. FalkorDB GraphRAG SDK: Graph-Native RAG at Scale

**Best for**: Production deployments, performance-critical applications, teams needing graph-native RAG

FalkorDB's GraphRAG SDK (https://github.com/FalkorDB/GraphRAG-SDK) represents the **most performant path from documents to queryable knowledge graphs**. Built on FalkorDB's ultra-fast graph database, it delivers native graph operations at scale with minimal latency.

**Key capabilities:**
- **Native graph operations**: Built directly on FalkorDB for optimal performance
- **Multi-model support**: OpenAI, Google Gemini, Anthropic, Groq, Ollama, and local models
- **Production-ready SDK**: Clean Python API with async support (`pip install graphrag_sdk`)
- **Proven reduction in hallucinations**: Up to 90% hallucination reduction in benchmarks
- **Flexible deployment**: Self-hosted or FalkorDB Cloud

**Why it matters:** FalkorDB achieved documented 90% hallucination reduction compared to traditional RAG while maintaining sub-50ms query latency. The SDK abstracts complexity while maintaining full graph query power.

**Real implementation (based on actual SDK v0.4):**

```python
# Install
# pip install graphrag_sdk

from graphrag_sdk import KnowledgeGraph, Ontology
from graphrag_sdk.models.openai import OpenAiGenerativeModel
from graphrag_sdk.source import Source

# Step 1: Configure environment (or use .env file)
# export FALKORDB_HOST="localhost"
# export FALKORDB_PORT=6379
# export OPENAI_API_KEY="your-key"

# Step 2: Initialize model
model = OpenAiGenerativeModel(model_name="gpt-4o")

# Step 3: Define or auto-detect ontology
ontology = Ontology.from_dataclass({
    "entities": [
        {"label": "Person", "properties": ["name", "role"]},
        {"label": "Organization", "properties": ["name", "industry"]},
        {"label": "Product", "properties": ["name", "category"]}
    ],
    "relations": [
        {"type": "WORKS_AT", "start": "Person", "end": "Organization"},
        {"type": "PRODUCES", "start": "Organization", "end": "Product"}
    ]
})

# Step 4: Create Knowledge Graph
kg = KnowledgeGraph(
    name="production_kg",
    ontology=ontology,
    model_config=KnowledgeGraphModelConfig.with_model(model)
)

# Step 5: Load data from various sources
# Supports: URLs, PDFs, CSV, JSON, TEXT
sources = [
    Source("https://example.com/document.pdf"),
    Source("./data/reports.csv"),
    Source("./documents/")
]

for source in sources:
    kg.process_sources([source])

# Step 6: Query using natural language
answer = kg.ask("What products does Organization X produce?")
print(answer)

# Or query directly with Cypher
results = kg.query("""
    MATCH (o:Organization {name: 'X'})-[:PRODUCES]->(p:Product)
    RETURN p.name as product
""")
```

**Multi-model flexibility:**

```python
# Switch between models easily
from graphrag_sdk.models.gemini import GeminiGenerativeModel
from graphrag_sdk.models.ollama import OllamaGenerativeModel

# Use Gemini for extraction
extraction_model = GeminiGenerativeModel(model_name="gemini-1.5-pro")

# Use local Ollama for Q&A (cost savings)
qa_model = OllamaGenerativeModel(
    model_name="llama3:8b",
    api_base="http://localhost:11434"
)

kg = KnowledgeGraph(
    name="hybrid_kg",
    ontology=ontology,
    model_config=KnowledgeGraphModelConfig.with_model(extraction_model)
)
```

**Multi-agent orchestration (v0.2+):**

```python
from graphrag_sdk import KGAgent, Orchestrator

# Create specialized agents
restaurants_kg = KnowledgeGraph(
    name="restaurants",
    ontology=restaurants_ontology,
    model_config=KnowledgeGraphModelConfig.with_model(model)
)

attractions_kg = KnowledgeGraph(
    name="attractions", 
    ontology=attractions_ontology,
    model_config=KnowledgeGraphModelConfig.with_model(model)
)

# Define agents
restaurants_agent = KGAgent(
    agent_id="restaurants",
    kg=restaurants_kg,
    introduction="I find the best restaurants for you."
)

attractions_agent = KGAgent(
    agent_id="attractions",
    kg=attractions_kg,
    introduction="I find tourist attractions."
)

# Orchestrate
orchestrator = Orchestrator(agents=[restaurants_agent, attractions_agent])
result = orchestrator.ask("Find me Italian restaurants near the Eiffel Tower")
```

**Use case**: Start here if you need production-grade performance, proven hallucination reduction, and a clean SDK. The combination of FalkorDB's speed (sub-50ms queries) with the GraphRAG SDK's abstractions makes it ideal for enterprise deployments.

### 2. Cognee: The Cognitive Memory Layer

**Best for**: Agentic AI systems, applications requiring persistent memory, modular architectures

Cognee (https://github.com/topoteretes/cognee) provides a **cognitive memory layer** for AI applications, combining graph structures with vector embeddings in a unified memory system. It's specifically designed for building AI agents that need to remember and reason about information across sessions.

**Key features:**
- **Graph + Vector hybrid**: Unified memory architecture combining structured knowledge graphs with semantic search
- **Modular pipeline**: Compose custom extraction, enrichment, and retrieval workflows
- **Multiple graph backends**: NetworkX, FalkorDB, Neo4j support via adapters
- **30+ data source connectors**: Documents, images, audio, conversations
- **Incremental learning**: Add knowledge progressively without full reprocessing

**Real implementation (based on actual v0.3.4 API):**

```python
# Install
# pip install cognee

import os
import cognee
from cognee.api.v1.search import SearchType

# Step 1: Configure (via environment or code)
os.environ["LLM_API_KEY"] = "YOUR_OPENAI_API_KEY"

# Or set programmatically
cognee.config.llm_api_key = "YOUR_OPENAI_API_KEY"

# Optional: Configure graph backend
# cognee.config.set_graph_database_provider("falkordb")  # or "neo4j", "networkx"

# Step 2: Add documents to memory
text = """
Natural language processing (NLP) is an interdisciplinary 
subfield of computer science and information retrieval.
"""

await cognee.add(text)  # Can also add files, URLs, etc.

# Or add from files/directories
await cognee.add("path/to/documents")  # Handles PDFs, images, etc.

# Step 3: Build knowledge graph (cognify = process + extract + build graph)
await cognee.cognify()

# Step 4: Search the cognitive memory
search_results = await cognee.search(
    SearchType.INSIGHTS,
    query_text="Tell me about NLP"
)

for result in search_results:
    print(result)
```

**Advanced pattern - Custom ontology:**

```python
# Use predefined ontology (OWL format supported)
await cognee.cognify(
    ontology_file_path="./schema/domain_ontology.owl"
)

# Query with different search types
insights = await cognee.search(
    SearchType.INSIGHTS,
    query_text="What are the main themes?"
)

graph_results = await cognee.search(
    SearchType.GRAPH_COMPLETION,
    query_text="What are the exact entities related to X?"
)
```

**Custom pipeline (advanced):**

```python
from cognee.tasks.graph import extract_graph_from_data
from cognee.tasks.documents import classify_documents, extract_chunks_from_documents
from cognee.tasks.storage import add_data_points
from cognee.modules.pipelines import run_tasks
from cognee.modules.pipelines.tasks.task import Task

# Define custom task pipeline
tasks = [
    Task(classify_documents),
    Task(extract_chunks_from_documents),
    Task(extract_graph_from_data),
    Task(add_data_points, task_config={"batch_size": 30})
]

# Run custom pipeline
await run_tasks(tasks, documents)
```

**Visualization:**

```python
from cognee.api.v1.visualize.visualize import visualize_graph

# Visualize the knowledge graph
await visualize_graph()  # Opens in browser
```

**Why it matters:** Cognee bridges the gap between simple retrieval and true cognitive memory. It's ideal for building AI agents that learn and reason over time, maintaining context across conversations and tasks. The modular architecture lets you customize the pipeline while the high-level API keeps simple use cases simple.

**Use case**: Choose Cognee when building agentic systems that need to accumulate knowledge progressively, or when you want the flexibility of multiple graph backends without vendor lock-in. The unified memory abstraction means you can switch from NetworkX (development) to FalkorDB (production) without rewriting code.

### 3. Microsoft GraphRAG: The Community-Based Approach

**Best for**: Global queries, thematic analysis, abstract reasoning tasks

Microsoft's GraphRAG pioneered the **community detection paradigm** that defines current best practices. Released open-source in 2024, it solves a fundamental limitation of traditional RAG: the inability to answer questions requiring understanding across an entire dataset.

**The key innovation:** Instead of retrieving chunks based on semantic similarity, GraphRAG:
1. Extracts entities and relationships into a graph
2. Applies hierarchical Leiden community detection
3. Generates LLM summaries for each community at multiple levels
4. Routes queries to either local (entity-specific) or global (theme-based) search

**Architecture comparison:**

```
Traditional RAG                     GraphRAG
────────────────                   ─────────────
Query → Vector Search          Query → Route to:
     → Retrieve Chunks                │
     → LLM Generate                   ├─ Local Search
                                      │  └─ Entity traversal
                                      │     → LLM Generate
                                      │
                                      └─ Global Search
                                         └─ Community summaries
                                            → LLM Generate
```

**When it excels:**
- "What are the main themes in this corpus?"
- "Compare the approaches across all documents"
- "What patterns emerge from the data?"

Traditional RAG struggles with these because chunking fragments information. GraphRAG maintains holistic understanding through community structures.

**Production evidence:** LinkedIn's implementation reduced ticket resolution time from 40 hours to 15 hours—a **63% improvement** in operational efficiency.

**Benchmark performance:**
- **70-80% win rate** on comprehensiveness vs. naive RAG
- **2-3% token usage** per query (vs. 10%+ for traditional RAG)
- **50% cost reduction** on abstract reasoning tasks

### 4. LightRAG: The Cost-Efficient Alternative

**Best for**: Budget-conscious deployments, dynamic knowledge bases

LightRAG emerged in October 2024 as the answer to GraphRAG's computational costs. It achieves **comparable accuracy with 10x token reduction** through dual-level retrieval.

**Key differentiators:**
- **Incremental updates**: Add new documents without full reprocessing
- **Built-in storage**: PostgreSQL backend included
- **Processing speed**: 3-5x faster than GraphRAG
- **Minimal quality loss**: <5% accuracy degradation in most benchmarks

**Cost comparison (1000 documents):**

| Approach | Initial Processing | Per Query | Monthly (1000 queries) |
|----------|-------------------|-----------|------------------------|
| GraphRAG | $45-60 | $0.08-0.12 | $80-120 |
| LightRAG | $35-40 | $0.008-0.012 | $8-12 |
| Vector RAG | $15-20 | $0.05-0.08 | $50-80 |

**Decision point:** If you're processing 1,500+ documents monthly, LightRAG's reduced token usage delivers 65-80% cost savings while maintaining production-quality results.

### 5. AutoSchemaKG: Automatic Schema Discovery (Research Framework)

**Best for**: Research projects, exploratory analysis, understanding cutting-edge KG construction

AutoSchemaKG (https://github.com/HKUST-KnowComp/AutoSchemaKG) represents **cutting-edge research** from HKUST on autonomous knowledge graph construction without predefined schemas. It's a research framework rather than a production library, best suited for researchers and advanced practitioners.

**Key innovation:** The ATLAS system (Automated Triple Linking And Schema induction) constructed 900+ million nodes and 5.9 billion edges by processing 50 million documents from Dolma corpus, achieving 95% semantic alignment with human-crafted schemas with zero manual intervention.

**What it actually provides:**

The repository contains:
- `atlas_rag/` - Main package with KG construction modules
- `atlas_full_pipeline.ipynb` - Complete pipeline notebook
- `example_scripts/` - Usage demonstrations
- Neo4j integration scripts

**Realistic usage (based on repository structure):**

```python
# Note: This is a research framework, not a production library
# Actual usage involves running Jupyter notebooks and scripts

# The framework processes documents through these stages:
# 1. Triple Extraction using LLMs
# 2. Conceptualization (organizing instances into categories)
# 3. Schema Induction (deriving schema from extracted triples)

# Conceptual workflow (adapted from their notebooks):
from atlas_rag.kg_construction import TripleExtractor
from atlas_rag.llm_generator import LLMGenerator

# Initialize components
extractor = TripleExtractor(
    llm_generator=LLMGenerator(model="gpt-4"),
    extract_events=True  # Models both entities and events
)

# Process documents (batch processing)
for document_batch in corpus:
    # Extract triples
    triples = extractor.extract_from_documents(document_batch)
    
    # Conceptualization happens automatically
    # Schema is induced from patterns in extracted triples
    
    # Store in Neo4j (their scripts handle this)
    store_in_neo4j(triples)

# Query the resulting graph using Neo4j Cypher
# The schema emerges from the data rather than being predefined
```

**What makes it research-grade vs production-ready:**

| Aspect | AutoSchemaKG | Production Tools |
|--------|--------------|------------------|
| Installation | Clone repo, setup environment | `pip install` |
| API | Jupyter notebooks, scripts | Clean Python API |
| Documentation | Research paper, code comments | Full API docs |
| Support | GitHub issues | Maintained SDKs |
| Use case | Exploratory research, understanding state-of-art | Production deployments |

**Key research findings** (from their paper):
- 95% semantic alignment with human schemas (zero manual intervention)
- 12-18% improvement on multi-hop QA tasks
- 9% improvement in LLM factuality
- Events preserve 90% of content vs 70% for entities alone

**When to use AutoSchemaKG:**

✅ **Use when:**
- Conducting research on automatic schema discovery
- Need to understand cutting-edge KG construction techniques
- Have time to work with Jupyter notebooks and experimental code
- Want to see how billion-scale KGs are built from scratch
- Researching event-based knowledge representation

❌ **Don't use when:**
- Need production-ready API today
- Require enterprise support and SLAs
- Team lacks research engineering experience
- Timeline is tight (use FalkorDB or Cognee instead)

**Practical recommendation:** Learn from AutoSchemaKG's research (automatic schema induction is powerful), but for production deployments, use FalkorDB or Cognee and manually define your schema based on domain expertise. The research shows what's possible; production tools deliver what's practical today.

**To experiment with the concepts:**

```bash
# Clone the repository
git clone https://github.com/HKUST-KnowComp/AutoSchemaKG
cd AutoSchemaKG

# Follow their README to setup environment
# Run their example notebooks to see the full pipeline

# Key notebook: atlas_full_pipeline.ipynb
# Shows end-to-end construction from documents to graph
```

The value isn't in using AutoSchemaKG as a library (it's not packaged that way), but in understanding the **principles** of automatic schema discovery that you can apply with other tools.

## The Technical Approach Decision Matrix

Choosing the right extraction approach depends on your data volume, accuracy requirements, and domain specificity. Here's the decision framework:

### Prompt-Based Extraction

**When to use:**
- Processing < 1,500 documents
- Need cross-domain flexibility
- Rapid prototyping without training data
- Schema evolution expected

**Performance:**
- 70-80% accuracy out of the box
- 12-25% hallucination rate
- Schema-driven prompts improve consistency 40-60%

**Implementation pattern:**

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

# Define schema-driven extraction prompt
template = """Extract entities and relationships from this text.

ENTITY TYPES: Person, Organization, Location, Product
RELATIONSHIP TYPES: WORKS_AT, FOUNDED, PRODUCES, LOCATED_IN

Format: (Subject, Relationship, Object)

TEXT: {text}

ENTITIES:
"""

prompt = PromptTemplate(template=template, input_variables=["text"])
llm = ChatOpenAI(temperature=0, model="gpt-4o")

chain = prompt | llm
result = chain.invoke({"text": document_text})
```

### Fine-Tuning with QLoRA

**When to use:**
- Domain specialization critical (medical, legal, financial)
- Processing > 1,500 documents (cost break-even)
- Have 10,000+ labeled training examples
- Can accept poor cross-domain generalization

**Performance improvements:**
- **210% accuracy gain**: 68.2% G-F1 vs 22.1% zero-shot
- **6.4% hallucination rate** vs 18.2% for few-shot
- **50% per-query cost reduction** (shorter prompts)

**Break-even analysis:**

| Documents | Prompt-based Cost | Fine-tuning Cost | Winner |
|-----------|------------------|------------------|--------|
| 500 | $750 | $1,200 ($350 + $850 inference) | Prompt |
| 1,500 | $2,250 | $1,925 ($350 + $1,575 inference) | **Fine-tune** |
| 5,000 | $7,500 | $3,925 ($350 + $3,575 inference) | **Fine-tune** |

**Fine-tuning workflow (simplified):**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import Dataset

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-v0.1",
    load_in_4bit=True,  # QLoRA quantization
    device_map="auto"
)

# Configure LoRA
lora_config = LoraConfig(
    r=16,  # Low-rank dimension
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# Prepare dataset (entity-relation triples)
dataset = Dataset.from_dict({
    "text": training_texts,
    "labels": training_labels
})

# Train (simplified - actual training requires more configuration)
trainer = Trainer(
    model=model,
    train_dataset=dataset,
    args=training_args
)
trainer.train()
```

**Critical limitation:** Fine-tuned models show **40% performance degradation** on cross-domain tasks. They excel in their specialty but shouldn't be used for general-purpose extraction.

### Hybrid LLM-Rule-Based Architecture

**Best for:** Organizations processing 1,000-10,000 documents where neither extreme makes sense

This approach balances quality and cost:
1. **LLM ontology definition**: Use GPT-4 to define entity types and relationships
2. **Rule-based extraction at scale**: Apply deterministic rules for common patterns
3. **LLM validation**: Use LLM to verify complex or ambiguous cases

**Performance:** 2.97/5 quality at $2.63 cost (vs $15-20 for pure LLM on 5,500 documents)

## Production Implementation: A Practical Guide

**Important note:** The following implementation guide combines patterns from FalkorDB GraphRAG SDK and Cognee with general best practices. Core SDK APIs (FalkorDB, Cognee) are accurate based on their documentation. Supporting patterns (chunking, monitoring, etc.) represent production best practices but should be adapted to your specific infrastructure.

Let's walk through building a production knowledge graph system end-to-end.

### Step 1: Schema Design

**Principle:** Define 3-7 node types and 5-15 relationship types. Too many reduces accuracy; too few loses important distinctions.

```python
# Example enterprise schema for FalkorDB/Cognee
from graphrag_sdk import Ontology

schema = Ontology(
    labels=[
        {
            "name": "Person",
            "properties": [
                {"name": "name", "type": "STRING"},
                {"name": "email", "type": "STRING"},
                {"name": "role", "type": "STRING"}
            ]
        },
        {
            "name": "Organization",
            "properties": [
                {"name": "name", "type": "STRING"},
                {"name": "industry", "type": "STRING"},
                {"name": "founded", "type": "INTEGER"}
            ]
        },
        {
            "name": "Product",
            "properties": [
                {"name": "name", "type": "STRING"},
                {"name": "category", "type": "STRING"},
                {"name": "price", "type": "FLOAT"}
            ]
        },
        {
            "name": "Location",
            "properties": [
                {"name": "name", "type": "STRING"},
                {"name": "type", "type": "STRING"},
                {"name": "coordinates", "type": "STRING"}
            ]
        }
    ],
    relationships=[
        {"start": "Person", "type": "WORKS_AT", "end": "Organization"},
        {"start": "Person", "type": "FOUNDED", "end": "Organization"},
        {"start": "Organization", "type": "PRODUCES", "end": "Product"},
        {"start": "Organization", "type": "LOCATED_IN", "end": "Location"}
    ]
)
```

**Best practice:** Involve domain experts in schema design. The 80/20 rule applies—20% of relationship types capture 80% of important connections.

### Step 2: Document Processing Pipeline

```python
import cognee
from graphrag_sdk import KnowledgeGraph
import asyncio

async def process_documents_cognee(directory_path: str):
    """Production document processing with Cognee"""
    
    # Configure Cognee
    cognee.config.set_llm_provider("openai")
    cognee.config.set_graph_database_provider("falkordb")
    
    # Add documents
    await cognee.add(directory_path, dataset_name="enterprise_docs")
    
    # Process with automatic chunking and extraction
    await cognee.cognify()
    
    return "Processing complete"

async def process_documents_falkordb(directory_path: str, batch_size: int = 10):
    """Production pipeline with FalkorDB GraphRAG SDK"""
    
    # Initialize knowledge graph
    kg = KnowledgeGraph(
        name="production_kg",
        model_config=KnowledgeGraphModelConfig.with_model(
            GenerationModel(model="gpt-4")
        )
    )
    
    # Set ontology
    kg.ontology = schema  # From Step 1
    
    # Load and process documents
    from langchain.document_loaders import DirectoryLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    
    loader = DirectoryLoader(directory_path, glob="**/*.pdf")
    documents = loader.load()
    
    # Chunk with overlap to prevent relationship fragmentation
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,  # 10% overlap
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    # Process in batches with retry logic
    results = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        try:
            for chunk in batch:
                kg.process_text(chunk.page_content)
            results.extend(batch)
        except Exception as e:
            print(f"Error processing batch {i}: {e}")
            # Exponential backoff
            await asyncio.sleep(4 ** (i % 3))
    
    return kg

# Run processing
kg = await process_documents_falkordb("./data")
```

### Step 3: Entity Resolution and Deduplication

A critical step often overlooked: merging duplicate entities.

```python
import cognee
from graphrag_sdk import KnowledgeGraph

async def deduplicate_entities_cognee():
    """Merge duplicate nodes using Cognee's built-in resolution"""
    
    # Cognee handles this automatically during cognify()
    # But you can also trigger manual resolution
    from cognee.tasks.graph import resolve_entities
    
    await resolve_entities(
        similarity_threshold=0.95,
        entity_types=["Person", "Organization"]
    )

def deduplicate_entities_falkordb(kg: KnowledgeGraph, node_type: str):
    """Merge duplicate nodes using FalkorDB"""
    
    # Query for potential duplicates using embeddings
    query = f"""
    MATCH (n:{node_type})
    MATCH (m:{node_type})
    WHERE n <> m 
      AND n.name =~ '(?i)' + m.name  // Case-insensitive fuzzy match
      OR vectorSimilarity(n.embedding, m.embedding) > 0.95
    RETURN n.name as name1, m.name as name2, 
           vectorSimilarity(n.embedding, m.embedding) as similarity
    """
    
    duplicates = kg.query(query)
    
    # Merge confirmed duplicates
    for dup in duplicates:
        if dup['similarity'] > 0.95:
            merge_query = f"""
            MATCH (n1:{node_type} {{name: $name1}})
            MATCH (n2:{node_type} {{name: $name2}})
            // Merge properties
            SET n1 += n2
            // Transfer relationships
            MATCH (n2)-[r]->(target)
            CREATE (n1)-[r2:{{type(r)}}]->(target)
            SET r2 = r
            // Delete duplicate
            DETACH DELETE n2
            """
            kg.query(merge_query, params={
                'name1': dup['name1'],
                'name2': dup['name2']
            })
```

### Step 4: Monitoring and Metrics

```python
from dataclasses import dataclass
from typing import Dict

@dataclass
class ExtractionMetrics:
    """Track production pipeline health"""
    documents_processed: int
    entities_extracted: int
    relationships_extracted: int
    avg_confidence: float
    error_rate: float
    processing_time: float
    token_usage: Dict[str, int]
    
    def log_to_monitoring(self):
        """Send to your monitoring system"""
        # CloudWatch, Datadog, etc.
        pass

def calculate_quality_metrics(extracted_graph, ground_truth=None):
    """Quality assessment"""
    metrics = {
        "entity_count": count_nodes(extracted_graph),
        "relationship_count": count_edges(extracted_graph),
        "avg_degree": average_node_degree(extracted_graph),
        "connected_components": count_components(extracted_graph)
    }
    
    if ground_truth:
        metrics.update({
            "precision": calculate_precision(extracted_graph, ground_truth),
            "recall": calculate_recall(extracted_graph, ground_truth),
            "f1": calculate_f1(extracted_graph, ground_truth)
        })
    
    return metrics
```

## Model Selection: The Performance-Cost Matrix

Different LLMs excel at different extraction tasks. Here's the current landscape:

| Model | Entity Recognition F1 | Relation Extraction F1 | Cost (per 1M tokens) | Best For |
|-------|----------------------|------------------------|---------------------|----------|
| GPT-4o | 92.1% | 87.3% | $2.50 / $10.00 | Highest accuracy |
| Claude 3.5 | 89.7% | 88.5% | $3.00 / $15.00 | Long documents (200K context) |
| Gemini 1.5 Pro | 87.9% | 85.1% | $1.25 / $5.00 | Multimodal (images + text) |
| Llama 3.1 70B | 87.3% | 84.2% | Self-hosted | Cost-effective at scale |
| GPT-4o-mini | 84.5% | 81.7% | $0.15 / $0.60 | Budget-conscious |

**Rule of thumb:**
- Start with GPT-4o for initial proof-of-concept
- Switch to Claude 3.5 if processing long documents
- Consider Llama 3.1 70B self-hosting for >10,000 documents/month (5-10x cost reduction)
- Use GPT-4o-mini for non-critical extraction (80% of accuracy at 6% of cost)

## Real-World Performance Benchmarks

Let's examine concrete performance data from production systems:

### Financial Services Knowledge Graph

**Setup:** 5,000 regulatory documents, 2M tokens
**Approach:** Fine-tuned Mistral-7B with domain lexicon
**Results:**
- Entity extraction: 91.3% F1
- Relationship extraction: 86.7% F1
- Processing time: 4 hours (vs 12 hours for zero-shot GPT-4)
- Cost: $1,200 total (vs $8,500 for GPT-4 API)
- Hallucination rate: 3.2% (vs 15.8% for prompt-based)

### Healthcare Clinical Trials Graph

**Setup:** 8,500 clinical trial documents
**Approach:** Hybrid (GPT-4o for extraction + rules for validation)
**Results:**
- 50,000 unique entities extracted
- 125,000 relationships identified
- 40% reduction in manual review time
- 94% accuracy on expert validation
- Integration with existing SNOMED CT ontology

### Manufacturing Supply Chain Graph

**Setup:** Real-time data from 200+ suppliers
**Approach:** LightRAG with incremental updates
**Results:**
- Query latency: 180ms average
- 60-70% reduction in information search time
- 500+ hours saved weekly across operations
- $500K annual cost savings
- 99.2% uptime over 6 months

## The Path Forward: Continuous Improvement

Knowledge graph construction isn't a one-time project—it's an evolving system. Successful implementations include:

**1. Feedback loops:**
```python
def collect_feedback(query, response, graph_context):
    """Capture user corrections"""
    feedback = {
        "timestamp": datetime.now(),
        "query": query,
        "response": response,
        "context": graph_context,
        "user_correction": get_user_input(),
        "confidence": response.confidence
    }
    store_feedback(feedback)
    
    # Trigger retraining if error rate exceeds threshold
    if calculate_error_rate() > 0.15:
        schedule_model_update()
```

**2. A/B testing extraction strategies:**
```python
# Test different chunking strategies
variants = [
    {"chunk_size": 1500, "overlap": 150},
    {"chunk_size": 2000, "overlap": 200},
    {"chunk_size": 2500, "overlap": 250}
]

results = compare_variants(variants, evaluation_set)
deploy_winner(results)
```

**3. Automated quality monitoring:**
```python
def monitor_extraction_quality():
    """Daily quality checks"""
    metrics = {
        "avg_entities_per_doc": calculate_avg_entities(),
        "relationship_density": calculate_density(),
        "orphan_node_rate": calculate_orphans(),
        "confidence_distribution": get_confidence_dist()
    }
    
    # Alert if metrics drift
    if detect_drift(metrics, baseline):
        alert_team("Extraction quality degradation detected")
```

## Key Takeaways

1. **Production readiness arrived in 2024**: Multiple mature tools exist for different use cases—FalkorDB for performance-critical deployments, Cognee for agentic systems, AutoSchemaKG for dynamic schema discovery

2. **Start simple, scale strategically**: Begin with Cognee's cognitive memory layer or FalkorDB's SDK for quick wins. Add complexity only when needed

3. **Fine-tuning economics favor scale**: Break-even at ~1,500 documents. Below this, prompt engineering suffices; above it, fine-tuning delivers 65-80% cost savings

4. **Schema design determines success**: Invest time upfront with domain experts—or leverage AutoSchemaKG's automatic discovery for exploratory work. The 80/20 rule applies—nail the core entity types and relationships first

5. **Monitor continuously**: Knowledge graphs require ongoing curation. Build feedback loops from day one

The knowledge graph construction toolchain has matured to the point where **any organization can now build production-grade systems** in weeks, not months. The question isn't whether to build knowledge graphs—it's which approach best fits your specific use case, data volume, and accuracy requirements.

In the next article, we'll explore how these knowledge graphs transform LLM applications through GraphRAG—the architectural pattern achieving 70-80% superiority over traditional RAG while using 97% fewer tokens.

---

*Interested in diving deeper? The open-source ecosystem provides excellent starting points:*
- *FalkorDB GraphRAG SDK (https://github.com/FalkorDB/GraphRAG-SDK) for production-grade graph operations*
- *Cognee (https://github.com/topoteretes/cognee) for cognitive memory layers in AI agents*
- *AutoSchemaKG (https://github.com/HKUST-KnowComp/AutoSchemaKG) for automatic schema discovery*
- *Microsoft's GraphRAG for community-based architectures*
