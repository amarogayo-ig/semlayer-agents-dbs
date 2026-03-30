# Token-Aware Semantic Pruning Layer

Code for the pruning prototype, accompanying the paper: **"Recall Is Not Enough: Token-Centric Metrics for Agentic Schema Access"** (aiDM 2026). Note that code for setting up the environment is not included, as it is proprietary.

## Overview

This codebase implements:
1. **Token-centric metrics** (Section 3): η (recall-per-token), B_N (cumulative token burden), κ (cost-per-reasoning-step), η_acc (execution-accuracy-per-token)
2. **Prototype pruning pipeline** (Section 4): Two-stage bi-encoder → cross-encoder pipeline with FK graph closure and multi-granularity column pruning
3. **Evaluation harness** (Section 5): Alpha sweep, recall/token measurement, baseline comparison, and downstream SQL accuracy via Claude API

## Project Structure

```
pruning_layer/
├── config.py              # Configuration constants (models, thresholds, pricing)
├── data_loader.py         # BIRD-SQL data loading + ground truth extraction
├── stage1_biencoder.py    # Stage 1: SFR-Embedding-Mistral retrieval
├── stage2_crossencoder.py # Stage 2: Cross-encoder scoring + threshold filtering
├── schema_graph.py        # FK graph closure (Steiner tree approximation)
├── pruner.py              # Full pipeline orchestration
├── serializer.py          # Schema → DDL serialization + token counting
├── metrics.py             # η, B_N, κ, η_acc computation
├── evaluate.py            # Evaluation harness (alpha sweep, tables, figures)
├── downstream.py          # Downstream SQL accuracy via Claude API
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download BIRD-SQL
```bash
# Download from: https://bird-bench.github.io/
# Place databases in data/bird-sql/databases/
# Place dev.json in data/bird-sql/dev.json
mkdir -p data/bird-sql
# Extract databases and dev set here
```

### 3. Set API key (for downstream evaluation only)
```bash
export ANTHROPIC_API_KEY=your_key_here
```

## Usage

### Run full evaluation (Sections 5.1–5.4)
```bash
python evaluate.py
```
This will:
- Load 1,000 BIRD-SQL queries
- Index all database schemas with the bi-encoder
- Run alpha sweep (0.1, 0.3, 0.5, 0.7, 0.9) with and without evidence
- Print comparison tables matching Tables 1–2 in the paper
- Save detailed results to `results/`

### Run downstream SQL accuracy (Section 5.5)
```bash
python downstream.py
```
This will:
- Run all 1,000 queries through Claude under 3 conditions (full, α=0.3, α=0.5)
- Execute generated SQL against BIRD-SQL databases
- Compare with gold results
- Print Table 3 data
- Save per-query results to `results/downstream/`

**Note**: Downstream evaluation requires an Anthropic API key and will make ~3,000 API calls.

### Use the pruning pipeline directly
```python
from data_loader import load_database_schema
from pruner import build_pipeline

# Build pipeline
pipeline = build_pipeline()

# Index a database
schema = load_database_schema("my_database")
pipeline.retriever.index_catalog({"my_database": schema})

# Prune for a query
from data_loader import EvalQuery
query = EvalQuery(
    question_id=0,
    db_id="my_database",
    question="What is the total revenue by region?",
    gold_sql="",
    evidence="",
)
result = pipeline.prune(query, schema, alpha=0.5)

print(f"Tokens: {result.token_count}")
print(result.serialized_schema)
```

### Compute metrics standalone
```python
from metrics import compute_all_metrics

m = compute_all_metrics(
    recall=0.85,
    tokens_schema=600,
    execution_accuracy=0.58,
)
print(f"η = {m.eta:.4f}")
print(f"B̂₁₀ = {m.B_N:.0f}")
print(f"κ = ${m.kappa:.4f}")
print(f"η_acc = {m.eta_acc:.4f}")
```

## Models

- **Bi-encoder**: [Salesforce/SFR-Embedding-Mistral](https://huggingface.co/Salesforce/SFR-Embedding-Mistral) — 4096-dim embeddings, sub-linear retrieval
- **Cross-encoder**: [cross-encoder/ms-marco-MiniLM-L-12-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-12-v2) — token-level cross-attention scoring
- **Downstream**: Claude Sonnet (claude-sonnet-4-20250514) via Anthropic API

## Hardware

Experiments run on a single NVIDIA A100 (40 GB), 64 GB RAM, 16-core CPU.
The bi-encoder and cross-encoder together require ~8 GB GPU memory.

## Key Configuration (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `STAGE1_TOP_K` | 20 | Bi-encoder candidates |
| `ALPHA_DEFAULT` | 0.5 | Pruning threshold |
| `ALPHA_BRIDGE` | 0.3 | Relaxed threshold for bridge tables |
| `COLUMN_SIGNIFICANCE` | 0.1 | Column-level pruning threshold |
| `PRICE_INPUT_PER_M` | $15.0 | Downstream model input pricing |
| `PRICE_OUTPUT_PER_M` | $75.0 | Downstream model output pricing |
