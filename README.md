# LLM-Powered Data Generation

> Generate, calibrate, and optimize training data at scale using Large Language Models, built on the Data-Juicer ecosystem.

## Overview

### What is this?

A pipeline for automatically creating high-quality question-answer datasets from raw text using LLMs. It takes existing text documents, generates QA pairs with an LLM, refines them through calibration and optimization passes, filters out low-quality results, and exports clean training data ready for fine-tuning.

### Why use this?

Building instruction-tuning and QA datasets by hand is slow and expensive. This pipeline automates the process: feed in your source documents, and get back structured QA pairs that have been reviewed and refined by the LLM itself. The multi-stage approach (generate → calibrate → optimize → filter) produces higher quality data than single-pass generation.

### When to use this?

Use this when you need to create training data from existing text corpora. It fits scenarios where you have domain-specific documents and need structured QA pairs, instruction-response pairs, or annotated datasets for fine-tuning LLMs.

**Example use cases:**
- Building instruction-tuning datasets from technical documentation
- Creating domain-specific QA training data from research papers or knowledge bases
- Augmenting existing QA datasets with refined, higher-quality versions
- Generating preference pairs for RLHF training
- Running batch LLM inference for text annotation at scale via Ray vLLM

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for API-based generation), **or**
- A GPU with 16+ GB VRAM (for local model / vLLM generation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-datajuicer-data-juicer-llm-powered-data-generation.git
cd workflow-datajuicer-data-juicer-llm-powered-data-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your API key
export OPENAI_API_KEY="sk-..."

# Run the pipeline with default config
python scripts/run_pipeline.py --config config/default.yaml

# Or use a pre-built example config
python scripts/run_pipeline.py --config config/examples/api_generation.yaml
```

---

## Project Structure

```
workflow-datajuicer-data-juicer-llm-powered-data-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                  # Default pipeline configuration
│   └── examples/
│       ├── api_generation.yaml       # API-based QA generation
│       ├── local_vllm_generation.yaml # Local vLLM generation
│       └── ray_vllm_pipeline.yaml    # Ray cluster batch inference
├── src/
│   ├── __init__.py
│   ├── generators/                   # LLM-based content generation
│   │   ├── __init__.py
│   │   └── qa_from_text.py           # Generate QA pairs from text
│   ├── calibrators/                  # Refine generated content
│   │   ├── __init__.py
│   │   └── qa_calibrator.py          # Calibrate QA for accuracy
│   ├── optimizers/                   # Improve content quality
│   │   ├── __init__.py
│   │   └── qa_optimizer.py           # Optimize QA pair quality
│   ├── filters/                      # Quality filtering
│   │   ├── __init__.py
│   │   ├── text_length_filter.py     # Filter by text length
│   │   ├── language_filter.py        # Filter by language
│   │   └── dedup_filter.py           # Remove duplicates
│   ├── exporters/                    # Dataset output
│   │   ├── __init__.py
│   │   └── dataset_exporter.py       # Export to JSONL/JSON/Parquet
│   ├── pipelines/                    # Pipeline orchestration
│   │   ├── __init__.py
│   │   ├── generation_pipeline.py    # Main pipeline orchestrator
│   │   └── ray_vllm_pipeline.py      # Ray vLLM batch inference
│   └── utils/                        # Shared utilities
│       ├── __init__.py
│       ├── config.py                 # Config loading and validation
│       └── model_loader.py           # Unified model loading
├── scripts/
│   ├── run_pipeline.py               # Main entry point
│   └── run_ray_pipeline.py           # Ray vLLM entry point
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_filters.py
    ├── test_generators.py
    └── test_exporters.py
```

**Why this structure?** The pipeline has distinct processing stages — generation, calibration/optimization, filtering, and export — each with different responsibilities and LLM interaction patterns. Organizing by stage type makes it straightforward to add new operators (e.g., a new captioning generator) without touching unrelated code. The `pipelines/` module ties everything together as an orchestrator.

---

## Configuration

All pipeline behaviour is controlled through a YAML config file. See `config/default.yaml` for the full template.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset_path` | Path to input data (JSONL, JSON, or Parquet) | *(required)* |
| `export_path` | Output file path | *(required)* |
| `llm_backend` | LLM backend: `"api"` or `"local"` | `"api"` |
| `api_model` | OpenAI-compatible model name | `"gpt-4o"` |
| `hf_model` | HuggingFace model name or path | `"Qwen/Qwen2.5-7B-Instruct"` |
| `enable_vllm` | Use vLLM acceleration for local models | `false` |
| `sampling_params.temperature` | Generation temperature | `0.7` |
| `sampling_params.top_p` | Nucleus sampling threshold | `0.95` |
| `sampling_params.max_new_tokens` | Max tokens to generate | `1024` |
| `pipeline` | Ordered list of operators to execute | *(required)* |
| `export_format` | Output format: `"jsonl"`, `"json"`, `"parquet"` | `"jsonl"` |
| `num_proc` | Parallel workers for non-LLM operations | `1` |

### Pipeline Operators

| Operator | Description | Key Params |
|----------|-------------|------------|
| `text_length_filter` | Keep samples within character length bounds | `min_len`, `max_len`, `field` |
| `language_filter` | Keep samples matching target languages | `languages`, `field` |
| `generate_qa_from_text` | Generate QA pairs from source text via LLM | `max_num` |
| `calibrate_qa` | Refine QA pairs for accuracy using LLM | `try_num` |
| `optimize_qa` | Improve QA pair quality through LLM rewriting | `try_num` |
| `deduplicate` | Remove duplicate samples by content hash | `fields` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Input Data

Create a JSONL file with one JSON object per line. Each object must have a `text` field:

```json
{"text": "Python is a high-level, general-purpose programming language..."}
{"text": "Machine learning is a subset of artificial intelligence..."}
```

#### 2. Choose Your LLM Backend

**API-based** (easiest, no GPU needed):
```yaml
llm_backend: "api"
api_model: "gpt-4o"
api_key_env: "OPENAI_API_KEY"
```

**Local HuggingFace model**:
```yaml
llm_backend: "local"
hf_model: "Qwen/Qwen2.5-7B-Instruct"
enable_vllm: false
```

**Local with vLLM acceleration** (fastest for GPU):
```yaml
llm_backend: "local"
hf_model: "Qwen/Qwen2.5-7B-Instruct"
enable_vllm: true
```

#### 3. Configure Your Pipeline

Define the sequence of operators in the `pipeline` section of your config:

```yaml
pipeline:
  # Pre-filter: remove very short/long texts
  - operator: "text_length_filter"
    params: { min_len: 100, max_len: 50000 }

  # Generate QA pairs
  - operator: "generate_qa_from_text"
    params: { max_num: 5 }

  # (Optional) Calibrate for accuracy
  - operator: "calibrate_qa"
    params: { try_num: 3 }

  # Post-filter: remove bad generations
  - operator: "text_length_filter"
    params: { min_len: 10, max_len: 10000, field: "response" }

  # Deduplicate
  - operator: "deduplicate"
    params: { fields: ["query", "response"] }
```

#### 4. Run the Pipeline

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

#### 5. Inspect the Output

The output JSONL file will contain samples with `query` and `response` fields alongside the original `text`:

```json
{"text": "Python is...", "query": "What is Python?", "response": "Python is a high-level..."}
```

### Running at Scale with Ray vLLM

For large datasets, use the Ray vLLM pipeline to distribute inference across a GPU cluster:

```bash
# Start a Ray cluster
ray start --head --num-gpus=1

# Run the Ray pipeline
python scripts/run_ray_pipeline.py --config config/examples/ray_vllm_pipeline.yaml
```

### CLI Options

```
python scripts/run_pipeline.py --help

Options:
  --config          Path to YAML config (required)
  --dataset-path    Override input dataset path
  --export-path     Override output path
  --llm-backend     Override LLM backend (api/local)
  --verbose         Enable debug logging
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions:
- Type hints on all function signatures
- Docstrings in Google style
- `logging` module for structured output

---

## References

- [Data-Juicer Repository](https://github.com/modelscope/data-juicer) — The data processing framework this workflow is built on
- [Data-Juicer Documentation](https://modelscope.github.io/data-juicer/) — Official docs
- [vLLM](https://github.com/vllm-project/vllm) — High-throughput LLM serving engine
- [Ray](https://www.ray.io/) — Distributed computing framework for scaling inference

---

## License

Apache License 2.0
