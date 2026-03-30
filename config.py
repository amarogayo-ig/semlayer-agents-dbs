"""
Configuration for the token-aware semantic pruning layer.
Corresponds to the experimental setup in Section 5.1 of the paper.
"""

# --- Models ---
BIENCODER_MODEL = "Salesforce/SFR-Embedding-Mistral"
CROSSENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"

# --- Pipeline parameters ---
STAGE1_TOP_K = 20           # Number of candidates from bi-encoder retrieval
ALPHA_DEFAULT = 0.5         # Default pruning threshold (Stage 2)
ALPHA_BRIDGE = 0.3          # Relaxed threshold for bridge tables
COLUMN_SIGNIFICANCE = 0.1   # Column-level attention weight threshold

# --- Evaluation thresholds to sweep ---
ALPHA_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]

# --- BIRD-SQL ---
BIRD_DB_DIR = "data/bird-sql/databases"
BIRD_DEV_JSON = "data/bird-sql/dev.json"
NUM_EVAL_QUERIES = 1000
RANDOM_SEED = 42

# --- Token counting ---
TOKENIZER_MODEL = "cl100k_base"  # tiktoken encoding (GPT-4/Claude compatible)

# --- Cost model (Section 3.1.3) ---
PRICE_INPUT_PER_M = 15.0    # $/M input tokens (downstream agent model)
PRICE_OUTPUT_PER_M = 75.0   # $/M output tokens
PRUNING_COST_PER_STEP = 0.0  # Amortized compute cost (local inference, ~0)

# --- Downstream evaluation ---
CLAUDE_MODEL = "claude-sonnet-4-20250514"
DOWNSTREAM_CONDITIONS = {
    "full_schema": None,       # No pruning
    "alpha_0.3": 0.3,
    "alpha_0.5": 0.5,
}

# --- Embedding dimensions ---
EMBEDDING_DIM = 4096  # SFR-Embedding-Mistral output dimension
