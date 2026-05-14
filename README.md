# LLM Gene-Gene Interaction Benchmark

This directory contains a small benchmark pipeline for testing whether language
models can answer human gene-pair relationship questions. The workflow is:

1. Build question sets from curated KEGG and Reactome gene-pair edges.
2. Query local instruction-tuned LLMs with vLLM.
3. Evaluate model answers against gold labels.

The benchmark uses `yes`, `no`, and `idk` labels. Questions are intended to test
conservative biological judgement rather than simple graph lookup.

## Directory Layout

```text
.
├── data/
│   ├── human_kegg
│   └── human_reactome
├── questions/
│   ├── diagnostic_balanced.jsonl
│   ├── realistic_eval.jsonl
│   └── realistic_train.jsonl
├── llm_output/
│   ├── realistic_eval_Llama-3.1-8B-Instruct_reasoning_responses.jsonl
│   ├── realistic_eval_Qwen2.5-7B-Instruct_reasoning_responses.jsonl
│   ├── realistic_eval_Qwen3.5-9B_reasoning_responses.jsonl
│   └── realistic_eval_gpt-oss-20b_reasoning_responses.jsonl
├── question_generation.py
├── llm_benchmark.py
├── llm_eval.py
├── 1-generate_questions.ipynb
├── 2-question_llms.ipynb
└── 3-eval_llm_output.ipynb
```

The notebooks are placeholders in the current checkout; the reusable logic is in
the Python modules.

## Data

`data/human_kegg` and `data/human_reactome` are CSV-format edge files.

The KEGG file is expected to contain:

```text
UniParc, UniProt1, UniProt2, GeneName1, GeneName2, score, pathway
```

The Reactome file is expected to contain:

```text
UniParc, UniProt1, UniProt2, GeneName1, GeneName2, complex, score, pathway
```

`question_generation.py` normalises these files, canonicalises undirected gene
pairs, and generates positive and approximate negative examples.

## Question Sets

The generated question files are JSONL files with one question per line.

Current files:

| File | Rows | Purpose |
| --- | ---: | --- |
| `questions/diagnostic_balanced.jsonl` | 900 | Balanced diagnostic set with equal `yes`, `no`, and `idk` sampling. |
| `questions/realistic_eval.jsonl` | 2000 | Evaluation set with a more realistic answer distribution. |
| `questions/realistic_train.jsonl` | 10000 | Larger training or prompt-development set. |

Each record contains a `question_id`, `task_type`, natural-language `question`,
gold `answer`, metadata, and the expected output schema.

## Python Dependencies

Create a Python virtual environment and install the Python dependencies with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dependency list is in `requirements.txt`. It includes core analysis
packages, notebook support, optional perturbation/expression helpers, and vLLM
for local GPU inference. If vLLM installation fails, check that the machine has
a compatible Linux/CUDA environment.

## Generate Questions

Example:

```python
from question_generation import (
    build_all_questions,
    build_training_and_eval_splits,
    write_jsonl,
)

edges, negatives, questions = build_all_questions(
    "data/human_kegg",
    "data/human_reactome",
    global_negative_n=5000,
    same_group_negative_per_group=0,
    max_positive_edges=25000,
    seed=0,
)

splits = build_training_and_eval_splits(
    questions,
    train_n=10000,
    realistic_eval_n=2000,
    diagnostic_n_per_answer=300,
    seed=0,
)

for name, items in splits.items():
    write_jsonl(items, f"questions/{name}.jsonl")
```

Run this from the repository root (`NEW/`) so the relative paths resolve.

## Run LLM Benchmarks

`llm_benchmark.py` runs a local vLLM model over a question JSONL file. It
supports two response modes:

| Mode | Description |
| --- | --- |
| `choice` | Constrained answer-only decoding over allowed choices. |
| `reasoning_json` | Asks the model for JSON containing `answer`, `confidence`, and `reasoning_summary`. |

Example:

```python
from llm_benchmark import run_vllm_benchmark

run_vllm_benchmark(
    questions_path="questions/realistic_eval.jsonl",
    output_path="llm_output/realistic_eval_Qwen2.5-7B-Instruct_reasoning_responses.jsonl",
    model_name="Qwen/Qwen2.5-7B-Instruct",
    response_mode="reasoning_json",
    batch_size=8,
    temperature=0.0,
    max_tokens=128,
)
```

Each output row includes the gold answer, parsed prediction, raw model text,
model confidence, reasoning summary, parse status, and question metadata.

## Evaluate Outputs

Use `llm_eval.py` to compute accuracy, invalid rate, IDK rate, per-class
precision/recall/F1, macro-F1, class balance, confusion matrices, and error
tables.

Example:

```python
from llm_eval import run_evaluation

results = run_evaluation(
    "llm_output/realistic_eval_Qwen2.5-7B-Instruct_reasoning_responses.jsonl",
    group_cols=("task_type",),
)

print(results["overall"])
print(results["by_group"])
print(results["confusion"])
results["errors"].head()
```

## Git Notes

Generated caches and temporary files should usually stay out of version control.
A typical `.gitignore` for this directory would include:

```gitignore
__pycache__/
*.pyc
.ipynb_checkpoints/
.env
```

Depending on the goal of the repository, consider whether `llm_output/` should be
tracked. The existing files are generated model outputs and can become large.
