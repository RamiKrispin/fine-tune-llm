# Fine-Tuning LLMs Tutorial Sequence Proposal

Status: draft proposal
Date: 2026-08-01

## Purpose

This tutorial sequence teaches practitioners how LLM fine-tuning works and how to apply it locally. SQL generation is the running case study, but the durable skill is the end-to-end fine-tuning workflow: deciding when fine-tuning is appropriate, preparing data, training adapters, evaluating the result, understanding the core parameters, and adapting the process to other use cases.

The preferred teaching pattern is:

1. Start with the problem and decision criteria.
2. Run a small local fine-tuning workflow with a framework.
3. Measure whether it helped.
4. Open the box and explain what happened.
5. Rebuild the important pieces with MLX.
6. Transfer the workflow to a new use case.

## Positioning

### Main promise

By the end of the sequence, learners can explain what fine-tuning changes inside an LLM workflow, select an appropriate fine-tuning method, build a dataset, run local LoRA or QLoRA fine-tuning, evaluate task performance, and implement a minimal fine-tuning pipeline with MLX.

### Running case study

The course uses a SQL AI agent as the applied example. The model receives a natural-language question, schema context, and business rules, then returns SQL. The surrounding agent components remain mostly fixed during experiments so learners can attribute changes to the model, data, or training configuration.

### Transferable use cases

SQL should be used as the main thread, but each major phase should include transfer notes for other use cases:

- Domain-specific support responses
- Structured extraction
- Classification or routing
- Report generation in a house style
- Tool-call formatting
- Code generation for a constrained framework

### Non-goals

- Training an LLM from random initialization
- Building a state-of-the-art text-to-SQL benchmark model
- Distributed training
- RLHF or large-scale preference optimization infrastructure
- Production database security as the main topic

These topics can be mentioned, but they should not become core implementation work.

## Audience and Prerequisites

Primary audience:

- Data scientists
- ML engineers
- AI engineers
- Software engineers building local AI workflows

Expected background:

- Intermediate Python
- Basic SQL
- Basic machine learning vocabulary
- Comfort with notebooks and command-line setup

Helpful but optional:

- Prior exposure to transformers
- Prior experience with PyTorch, Hugging Face, or MLX
- Apple Silicon hardware for the local-first path

## Recommended Technical Direction

The local-first implementation should use Apple Silicon as the primary environment.

Recommended stack:

- MLX for first-principles implementation
- MLX-LM for the high-level local fine-tuning path
- DuckDB as the primary SQL execution engine and dialect
- SQLGlot for parsing, dialect normalization, and static inspection
- Jupyter notebooks as the learner-facing code interface
- `uv` for the native Python environment and dependency lock

Framework comparison topics:

- MLX-LM
- Unsloth
- Hugging Face TRL and PEFT

Important caveat: framework support changes quickly. At implementation time, verify the exact local training path for Unsloth, especially macOS and MLX support. MLX-LM is currently the cleaner primary path for local Apple Silicon fine-tuning because it directly supports LLM generation, LoRA, QLoRA, full fine-tuning, data formats, adapter fusion, and Apple Silicon execution.

### Environment policy

The core course should use a native macOS `uv` virtual environment, not Docker. MLX relies on Apple Silicon and Metal acceleration, and Docker Desktop on macOS runs Linux containers inside a VM, which makes MLX GPU acceleration a poor fit for the main learner path.

Docker can be offered as an optional secondary path for CPU-safe supporting work:

- Data preparation
- SQL database setup
- Evaluation utilities
- Non-MLX framework comparison

The course should not require running MLX training inside Docker.

Recommended setup artifacts:

- `pyproject.toml` for dependencies
- `uv.lock` for reproducibility
- `.python-version` for the supported Python version
- `SETUP.md` for Apple Silicon setup, notebook kernel setup, and troubleshooting

### SQL engine policy

DuckDB should be the default database for the SQL case study. The main tutorial path should teach the DuckDB SQL dialect. SQLite can be mentioned as a lightweight alternative, but should not be the primary implementation target.

Use a file-backed database for reproducibility:

```text
datasets/processed/sql_case_study.duckdb
```

Use a read-only connection for evaluation and generated SQL execution. Model-generated SQL should be treated as untrusted code, even in a local tutorial. The evaluator should combine parsing, allowlisting, DuckDB read-only mode, and resource limits.

Recommended DuckDB evaluation guardrails:

- Parse generated SQL with SQLGlot using the DuckDB dialect.
- Allow only a single `SELECT` statement or `WITH ... SELECT` query.
- Reject `CREATE`, `INSERT`, `UPDATE`, `DELETE`, `DROP`, `COPY`, `ATTACH`, `INSTALL`, `LOAD`, `PRAGMA`, and `SET`.
- Open the DuckDB database in read-only mode during evaluation.
- Disable external access where practical.
- Disable extension autoinstall and autoload where practical.
- Limit memory, temporary disk usage, and threads.
- Add application-level timeout handling.
- Canonicalize unordered results unless the task explicitly requires `ORDER BY`.

Reference links to verify during build:

- MLX: https://github.com/ml-explore/mlx
- MLX-LM LoRA docs: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md
- Unsloth docs: https://unsloth.ai/docs
- Hugging Face PEFT: https://huggingface.co/docs/peft
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl

## Tutorial Sequence

### Tutorial 1: When Should You Fine-Tune?

Learning goals:

- Explain what LLM fine-tuning is and what it changes.
- Compare prompting, RAG, tool use, continued pretraining, supervised fine-tuning, LoRA, QLoRA, and preference tuning.
- Identify situations where fine-tuning is a good fit.
- Identify situations where fine-tuning is the wrong first move.
- Introduce SQL generation as the running case study.

Expected outcome:

- Learners can decide whether a problem should use prompting, RAG, tools, fine-tuning, or a combination.
- Learners understand that fine-tuning improves behavior learned from examples, but does not replace retrieval, validation, or application logic.

Code required: no

Code contents:

- None required.
- Optional lightweight decision worksheet can be provided as Markdown or CSV.

Supporting notebook:

- None required.

### Tutorial 2: How Supervised Fine-Tuning Works

Learning goals:

- Explain causal language modeling in practical terms.
- Understand tokens, prompts, completions, chat templates, labels, teacher forcing, and loss masking.
- Explain the difference between full fine-tuning and parameter-efficient fine-tuning.
- Understand why training loss and task accuracy are related but not the same thing.

Expected outcome:

- Learners can describe what happens during supervised fine-tuning without relying on framework magic.
- Learners can inspect a single formatted training example and identify which tokens contribute to the loss.

Code required: yes

Code contents:

- Load a tokenizer.
- Format one SQL training example as chat or prompt/completion data.
- Tokenize the example.
- Create labels.
- Mask prompt tokens so only the assistant SQL response contributes to loss.
- Visualize token positions, attention mask, and label mask.
- Show a toy cross-entropy loss calculation.

Supporting notebook:

- `notebooks/02_sft_mechanics.ipynb`

Notebook outcome:

- A small, inspectable example that demystifies SFT before learners train anything expensive.

### Tutorial 3: Build the SQL Baseline and Evaluation Harness

Learning goals:

- Separate the SQL agent from the SQL-generating model.
- Build a fixed baseline prompt that includes question, schema, and business rules.
- Create a small local database snapshot.
- Define metrics before training.
- Understand why row-level random splits can leak schema knowledge.

Expected outcome:

- Learners have a reproducible baseline for the base model.
- Learners can run a fixed evaluation set and record validity, execution accuracy, latency, and token usage.

Code required: yes

Code contents:

- Create or load a small DuckDB database.
- Define schema serialization.
- Define a fixed prompt template.
- Run baseline inference through the selected local model path.
- Parse generated SQL.
- Execute safe read-only queries.
- Compare generated results to expected results.
- Save predictions and metric summaries.

Supporting notebook:

- `notebooks/03_sql_baseline_eval.ipynb`

Notebook outcome:

- A baseline report comparing natural-language questions, generated SQL, expected SQL, execution result, and error class.

### Tutorial 4: Prepare Fine-Tuning Data

Learning goals:

- Design a fine-tuning data contract for text-to-SQL.
- Convert raw examples into model-ready instruction records.
- Add schema and business-rule context.
- Create train, validation, and test splits that reduce leakage.
- Detect common data quality issues.
- Understand synthetic data generation risks.

Expected outcome:

- Learners produce versioned `train.jsonl`, `valid.jsonl`, and `test.jsonl` files.
- Learners can explain why each field exists and how it affects model behavior.

Code required: yes

Code contents:

- Load raw examples from CSV, JSON, or handcrafted fixtures.
- Normalize questions, schema text, business rules, and SQL.
- Validate SQL syntax.
- Execute expected SQL against the database snapshot.
- Build chat-format or prompt/completion JSONL.
- Split by database, schema, or scenario rather than naive row split.
- Create a data card with counts, token lengths, and quality warnings.

Supporting notebook:

- `notebooks/04_prepare_finetuning_data.ipynb`

Notebook outcome:

- A clean dataset directory, for example:

```text
datasets/processed/sql_generation/
  train.jsonl
  valid.jsonl
  test.jsonl
  data_card.md
```

### Tutorial 5: Fine-Tune Locally with a Framework

Learning goals:

- Install and configure the high-level local fine-tuning stack.
- Select a small base model appropriate for local hardware.
- Run LoRA or QLoRA fine-tuning.
- Save adapters and training logs.
- Run inference with the adapter.
- Understand what the framework handled automatically.

Expected outcome:

- Learners produce a working fine-tuned adapter and can compare its SQL output against the base model.

Code required: yes

Code contents:

- Environment check for Apple Silicon and Python packages.
- Model selection and memory guidance.
- MLX-LM LoRA or QLoRA training command or Python wrapper.
- Adapter output management.
- Inference with base model and adapted model.
- Logging of training loss and validation loss.
- Optional framework comparison notes for Unsloth and Hugging Face PEFT/TRL.

Supporting notebook:

- `notebooks/05_local_framework_finetune.ipynb`

Notebook outcome:

- A trained adapter directory and a simple before/after sample comparison.

### Tutorial 6: Understand the Core Fine-Tuning Parameters

Learning goals:

- Explain learning rate, batch size, gradient accumulation, sequence length, epochs or iterations, LoRA rank, LoRA alpha, LoRA dropout, target modules, quantization, and adapter merging.
- Understand tradeoffs among quality, memory, speed, and overfitting.
- Run small controlled experiments.

Expected outcome:

- Learners can choose reasonable starting parameters and diagnose common training problems.

Code required: yes

Code contents:

- Run short experiments varying one parameter at a time.
- Track memory, runtime, validation loss, and SQL execution accuracy.
- Compare low-rank and higher-rank adapters.
- Compare shorter and longer sequence length settings.
- Compare base, LoRA, QLoRA, and optionally merged adapters.

Supporting notebook:

- `notebooks/06_finetuning_parameter_labs.ipynb`

Notebook outcome:

- A small experiment table with practical parameter recommendations.

### Tutorial 7: Evaluate and Diagnose the Fine-Tuned Model

Learning goals:

- Evaluate model quality with task-level metrics, not training loss alone.
- Understand exact match, syntax validity, execution accuracy, latency, token usage, and unsafe-query rate.
- Build an error taxonomy for SQL generation.
- Diagnose whether failures come from data, prompting, model capacity, training configuration, or evaluation design.

Expected outcome:

- Learners can produce a fair before/after evaluation and explain where the fine-tuned model improved or regressed.

Code required: yes

Code contents:

- Load predictions from base and adapted models.
- Parse SQL with SQLGlot.
- Execute read-only SQL against a fixed database snapshot.
- Compare result sets.
- Categorize errors such as syntax error, wrong table, wrong column, missing filter, wrong aggregation, unsafe statement, timeout, or ambiguous request.
- Generate a Markdown evaluation report.

Supporting notebook:

- `notebooks/07_evaluate_and_diagnose.ipynb`

Notebook outcome:

- A reproducible evaluation report suitable for model iteration decisions.

### Tutorial 8: Implement LoRA Layers in MLX

Learning goals:

- Understand the LoRA update equation at the layer level.
- Implement a LoRA-wrapped linear layer.
- Freeze base weights and train only adapter weights.
- Count trainable parameters.
- Validate adapter behavior before training.

Expected outcome:

- Learners can implement and test the core LoRA mechanism with MLX.

Code required: yes

Code contents:

- Create a minimal MLX linear layer example.
- Add low-rank matrices `A` and `B`.
- Apply LoRA scaling.
- Freeze original weights.
- Verify trainable parameter counts.
- Confirm that zero-initialized or inactive adapters do not change outputs.
- Run a tiny synthetic regression or classification example to prove gradients update only the adapter.

Supporting notebook:

- `notebooks/08_lora_from_scratch_mlx.ipynb`

Notebook outcome:

- A tested educational LoRA layer implementation.

### Tutorial 9: Build a Minimal MLX Fine-Tuning Loop

Learning goals:

- Connect data formatting, tokenization, masking, model forward pass, loss, gradients, optimizer updates, validation, and checkpoints.
- Understand the minimum components required for a supervised fine-tuning loop.
- Compare the first-principles trainer with the framework trainer.

Expected outcome:

- Learners build a small but complete MLX training loop for adapter fine-tuning.

Code required: yes

Code contents:

- Load a small pretrained model compatible with MLX.
- Load JSONL training data.
- Tokenize and batch examples.
- Apply label masking.
- Inject or configure LoRA adapters.
- Run forward pass and loss.
- Compute gradients.
- Apply optimizer updates.
- Track training and validation loss.
- Save and resume adapter checkpoints.
- Generate SQL with the trained adapter.

Supporting notebook:

- `notebooks/09_minimal_mlx_trainer.ipynb`

Notebook outcome:

- A minimal educational trainer plus a parity comparison against the high-level framework run.

### Tutorial 10: Apply the Workflow and Transfer to New Use Cases

Learning goals:

- Integrate the fine-tuned model into the SQL agent workflow.
- Add practical guardrails around SQL generation.
- Package the model artifacts and evaluation report.
- Adapt the same fine-tuning workflow to another use case.

Expected outcome:

- Learners can apply the completed workflow to SQL and design a credible fine-tuning plan for their own problem.

Code required: yes

Code contents:

- Load the selected adapter for inference.
- Use a fixed SQL agent interface.
- Validate generated SQL.
- Enforce read-only execution.
- Add timeouts and row limits.
- Log prompt, generated SQL, validation result, execution result, latency, and model version.
- Create a reusable fine-tuning project template for a second use case.

Supporting notebook:

- `notebooks/10_apply_and_transfer.ipynb`

Notebook outcome:

- A working local SQL generation demo and a reusable adaptation worksheet for non-SQL tasks.

## Supporting Code Plan

The code should be notebook-first for learners, with reusable helper modules kept small and transparent.

Recommended repository layout:

```text
fine-tune-llm/
  README.md
  Fine_Tuning_LLMs_Tutorial_Sequence_Proposal.md
  .python-version
  pyproject.toml
  uv.lock
  SETUP.md
  datasets/
    raw/
    processed/
      sql_case_study.duckdb
    synthetic/
  notebooks/
    02_sft_mechanics.ipynb
    03_sql_baseline_eval.ipynb
    04_prepare_finetuning_data.ipynb
    05_local_framework_finetune.ipynb
    06_finetuning_parameter_labs.ipynb
    07_evaluate_and_diagnose.ipynb
    08_lora_from_scratch_mlx.ipynb
    09_minimal_mlx_trainer.ipynb
    10_apply_and_transfer.ipynb
  src/
    ft_tutorial/
      __init__.py
      db.py
      data.py
      sql_eval.py
      prompt_templates.py
      metrics.py
      mlx_lora.py
      training.py
      reporting.py
  outputs/
    adapters/
    predictions/
    reports/
  tests/
```

Notebook principles:

- Each notebook should run top to bottom.
- Each notebook should start with a small environment check.
- Long-running cells should have a small default configuration.
- Expensive experiments should be clearly marked as optional.
- Every notebook should save its important artifact under `outputs/`.
- Every notebook should include a "what to inspect" section after the main run.
- Helper code should be imported from `src/ft_tutorial/` only when it reduces clutter.
- The course should avoid hiding the important learning mechanics behind large helper functions.

Shared helper modules:

- `db.py`: create and connect to the DuckDB case-study database.
- `data.py`: load examples, normalize fields, write JSONL, summarize token lengths.
- `sql_eval.py`: parse SQL, enforce read-only rules, execute queries, compare results.
- `prompt_templates.py`: format SQL generation prompts and chat messages.
- `metrics.py`: compute syntax validity, execution accuracy, exact match, latency, token counts, unsafe-query rate.
- `mlx_lora.py`: educational LoRA layer and adapter utilities.
- `training.py`: batching, masking, training loop helpers for the MLX chapter.
- `reporting.py`: write Markdown summaries from metrics and error analysis.

## Implementation Plan by Phases

### Phase 1: Course Specification

Deliverables:

- Final course spec
- Tutorial-by-tutorial scope
- Repository structure
- Naming conventions
- Hardware assumptions
- Model and dataset choices
- Evaluation criteria

Exit criteria:

- The tutorial sequence is approved.
- The primary local stack is selected.
- The SQL case study is narrow enough to complete locally.

### Phase 2: Case Study and Evaluation Harness

Deliverables:

- Local SQL database fixture
- DuckDB schema and seed data
- Baseline SQL generation prompt
- Evaluation dataset
- SQL validation and execution utilities
- Baseline report

Exit criteria:

- Base model can be evaluated reproducibly against a file-backed DuckDB database.
- Metrics are frozen before fine-tuning starts.
- Generated SQL is evaluated through the read-only DuckDB execution path.

### Phase 3: Data Preparation Workflow

Deliverables:

- Raw example format
- Cleaned dataset
- Train, validation, and test splits
- Data card
- Notebook 04

Exit criteria:

- Dataset passes syntax and execution checks.
- Splits avoid obvious schema leakage.
- Token lengths fit the selected local model configuration.

### Phase 4: High-Level Local Fine-Tuning

Deliverables:

- Environment setup
- Notebook 05
- First adapter
- Training logs
- Before/after sample predictions

Exit criteria:

- Learners can complete a small local training run.
- Adapter inference works.
- Outputs are saved in a consistent location.

### Phase 5: Parameter Experiments and Evaluation

Deliverables:

- Notebook 06
- Notebook 07
- Experiment summary report
- Error taxonomy

Exit criteria:

- Learners can interpret common fine-tuning parameters.
- Learners can explain whether the adapter improved the SQL task and why.

### Phase 6: First-Principles MLX Implementation

Deliverables:

- Notebook 08
- Notebook 09
- Educational LoRA implementation
- Minimal MLX training loop
- Checkpoint save and resume path

Exit criteria:

- Learners can trace the path from dataset row to loss to adapter update.
- The first-principles implementation has correctness checks.

### Phase 7: Application and Transfer

Deliverables:

- Notebook 10
- Local SQL agent demo
- Read-only SQL guardrails
- Model card and evaluation report template
- Transfer worksheet for other use cases

Exit criteria:

- The SQL demo runs locally.
- Learners have a repeatable process for applying fine-tuning outside SQL.

### Phase 8: QA, Polish, and Release

Deliverables:

- Run-through of every notebook from a clean environment
- Dependency lock or environment file
- README
- Troubleshooting guide
- Runtime and memory notes
- Optional short slides or diagrams

Exit criteria:

- All notebooks run top to bottom.
- Artifacts are reproducible.
- Known limitations are documented.
- The sequence is ready for learners.

## Key Design Decisions to Make Next

These decisions should be settled before writing the notebooks:

- Primary base model: choose one small model as the default path.
- SQL engine: use DuckDB for the main path.
- SQL dialect: use the DuckDB dialect for the main path.
- Dataset source: choose handcrafted examples, WikiSQL-style examples, Spider-style examples, or a hybrid.
- Hardware floor: define minimum and recommended Mac memory.
- Framework path: confirm whether the first high-level run uses MLX-LM only, or includes an Unsloth comparison lab.
- Lesson format: decide whether this is a written tutorial series, video course, workshop, or book-style course.
- Duration: estimate time per tutorial and total learner commitment.
- Publishing target: GitHub repo, blog series, course platform, or internal workshop.

## Additional Items That Are Missing From the Current Plan

The current outline is strong, but these items should be added before production:

- A precise learner persona and prerequisite checklist
- A clear definition of "from scratch"
- A fixed model and dataset for the core path
- Hardware tiers and runtime expectations
- Installation and troubleshooting instructions
- Dataset licensing and model licensing notes
- A reproducibility policy: pinned versions, seeds, saved outputs, and model revisions
- A data leakage policy for SQL schemas and examples
- A safety policy for generated SQL
- Evaluation acceptance criteria for each model run
- A model card template for trained adapters
- A data card template for training datasets
- Optional tracks for learners without Apple Silicon
- Optional stretch labs for multiple models, multiple SQL dialects, synthetic data generation, and framework comparison

## Recommended First Milestone

The first concrete milestone should be a thin vertical slice:

1. Create a tiny SQL database.
2. Create 20 to 50 SQL generation examples.
3. Build the baseline prompt and evaluation harness.
4. Fine-tune a small adapter with MLX-LM.
5. Evaluate base model versus adapter.
6. Document the results and friction.

This milestone validates the hardest practical assumptions before investing in the full tutorial sequence.
