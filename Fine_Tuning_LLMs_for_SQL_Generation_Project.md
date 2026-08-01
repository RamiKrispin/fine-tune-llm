# Fine-Tuning LLMs for SQL Generation
## From Frameworks to First Principles

# Vision

This project teaches LLM fine-tuning by using **SQL generation** as the running example.

The objective is **not** to build the best SQL model. The objective is to help readers understand how modern fine-tuning works by progressively removing abstractions.

Learning path:

1. Fine-tune with a high-level framework (Unsloth)
2. Understand why it works
3. Rebuild the core components from scratch using MLX
4. Apply the resulting model inside a production SQL AI Agent

---

# Target Audience

- ML Engineers
- Data Scientists
- AI Engineers
- Software Engineers
- Anyone wanting to understand LLM fine-tuning on Apple Silicon

---

# Book / Course Structure

## Part I — Foundations

### Chapter 1 — Why Fine-Tune?

Topics

- Prompt Engineering
- RAG
- Fine-Tuning
- When each technique should be used
- SQL generation as motivating example

Deliverable

A baseline SQL agent without fine-tuning.

---

### Chapter 2 — How LoRA Works

Topics

- Why full fine-tuning is expensive
- Low Rank Adaptation
- Rank
- Alpha
- Target modules
- Trainable parameters
- Adapter merging

Visuals

- Matrix decomposition
- Frozen weights vs adapters

---

## Part II — Fine-Tuning with Unsloth

### Chapter 3 — Preparing the Dataset

Dataset structure

Question

Schema

Business Rules

Expected SQL

Topics

- Instruction datasets
- Chat templates
- Train/validation split
- Data cleaning
- Synthetic data generation
- Negative examples

---

### Chapter 4 — First Fine-Tuned Model

Topics

- Installing Unsloth
- Selecting a base model
- Loading datasets
- Training
- Saving adapters
- Inference

Suggested models

- Gemma
- Qwen
- Llama

---

### Chapter 5 — Evaluation

Metrics

- Syntax accuracy
- Execution accuracy
- Exact Match
- Latency
- Token usage

Benchmark

Compare

- Base model
- Prompt engineering
- Fine-tuned model

---

## Part III — Under the Hood (MLX)

Goal

Reimplement the important pieces hidden by Unsloth.

### Chapter 6 — Building LoRA in MLX

Topics

- MLX tensors
- Linear layers
- Freezing weights
- Adapter injection
- Forward pass

---

### Chapter 7 — Writing the Training Loop

Topics

- Loss function
- Optimizer
- Gradients
- Checkpoints
- Validation

Result

A minimal educational LoRA trainer.

---

## Part IV — Advanced Topics

- Hyperparameter tuning
- Sequence length
- Batch size
- Learning rate
- Adapter rank
- Curriculum learning
- Dataset balancing
- Continual fine-tuning

---

## Part V — Production

Topics

- Serving adapters
- Quantization
- Merging adapters
- Model versioning
- Evaluation pipelines
- SQL guardrails
- SQLGlot validation
- Read-only enforcement
- Monitoring

---

# Implementation Defaults

Primary local environment

- Native macOS Python environment managed with `uv`
- MLX and MLX-LM run directly on Apple Silicon with Metal acceleration
- Docker is optional for CPU-safe supporting work only, such as data preparation, SQL setup, and evaluation utilities
- The core path should not require running MLX training inside Docker

Primary SQL engine

- DuckDB
- File-backed database for reproducible evaluation
- Main SQL dialect: DuckDB SQL
- SQLite can be mentioned as a lightweight alternative, but should not be the core implementation target

SQL execution guardrails

- Treat model-generated SQL as untrusted code
- Parse generated SQL before execution
- Allow only single read-only `SELECT` or `WITH ... SELECT` queries
- Reject DDL, DML, extension, file-access, and configuration statements
- Use read-only DuckDB connections for evaluation
- Apply memory, temporary storage, thread, and timeout limits
- Canonicalize unordered results unless the task explicitly requires ordering

---

# Companion Repository

```
sql-finetuning/
│
├── pyproject.toml
├── uv.lock
├── SETUP.md
├── book/
├── docs/
├── datasets/
│   ├── raw/
│   ├── processed/
│   │   └── sql_case_study.duckdb
│   └── synthetic/
├── notebooks/
├── unsloth/
├── mlx/
├── evaluation/
├── serving/
├── sql-agent/
└── assets/
```

# Learning Philosophy

Each chapter should answer three questions:

1. What problem are we solving?
2. How does the framework solve it?
3. How would we implement it ourselves?

The SQL generation example remains constant throughout the project so readers focus on understanding fine-tuning rather than learning a new domain.

# Stretch Goals

- Build a synthetic SQL dataset generator
- Support multiple SQL dialects
- Benchmark multiple open-weight models
- Publish reproducible MLX and Unsloth benchmarks on Apple Silicon
- Integrate the final model into a production SQL AI agent
