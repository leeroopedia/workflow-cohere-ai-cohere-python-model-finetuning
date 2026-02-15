# Cohere Model Fine-Tuning Workflow

> End-to-end pipeline for fine-tuning Cohere language models on custom datasets using the Cohere Python SDK.

## Overview

### What is this?

A complete workflow for adapting Cohere's base language models to your specific domain or task using your own training data. It wraps the Cohere Fine-tuning API into a structured pipeline covering dataset upload, training configuration, job monitoring, and inference with the resulting model.

### Why use this?

When prompt engineering alone doesn't achieve the quality you need, fine-tuning lets the model learn your domain's patterns, terminology, and expected output style directly from examples. Without this workflow, you'd need to manually manage dataset validation, poll for training status, and wire together multiple API calls. This project organizes those steps into reusable modules with configuration-driven execution.

### When to use this?

Use this workflow when:

- You have labeled examples (50+ conversation pairs recommended) in your target domain
- Base model responses need improvement in tone, accuracy, or format for your use case
- You want reproducible fine-tuning runs with tracked hyperparameters

**Example use cases:**
- Training a customer support chatbot on your company's FAQ and ticket history
- Adapting a model to generate responses in a specific writing style or format
- Building a domain-specific assistant (legal, medical, technical) with specialized knowledge
- Creating a classification model fine-tuned on your labeling taxonomy

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Cohere API key](https://dashboard.cohere.com/api-keys) with fine-tuning permissions
- Training data in JSONL format (see [Data Format](#data-format) below)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cohere-ai-cohere-python-model-finetuning.git
cd workflow-cohere-ai-cohere-python-model-finetuning
pip install -r requirements.txt
```

### Set your API key

```bash
export CO_API_KEY="your-cohere-api-key"
```

### Generate sample data (optional)

```bash
python scripts/generate_sample_data.py --output data/train.jsonl --num-examples 50
```

### Run the full pipeline

```bash
python scripts/finetune.py --config config/default.yaml
```

---

## Project Structure

```
workflow-cohere-ai-cohere-python-model-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── config_loader.py          # YAML config loading with overrides
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset_manager.py    # Dataset upload and validation
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Fine-tuning job configuration and creation
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── tracker.py            # Training status polling and metrics
│   └── inference/
│       ├── __init__.py
│       └── chat.py               # Chat inference with fine-tuned models
├── scripts/
│   ├── finetune.py               # Full pipeline entry point
│   ├── monitor.py                # Monitor an existing job
│   ├── test_model.py             # Test inference with a fine-tuned model
│   └── generate_sample_data.py   # Generate sample training data
└── examples/
    └── quickstart.py             # Single-file quickstart example
```

**Why this structure?** The workflow is organized around the fine-tuning lifecycle stages (data, training, monitoring, inference), each in its own module. This mirrors how practitioners think about the process and makes it easy to use individual stages independently — for example, monitoring a job that was submitted hours ago, or testing a model that was trained previously.

---

## Configuration

All settings are managed through YAML configuration files. Copy `config/default.yaml` and customize for your experiment.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset.name` | Display name for the uploaded dataset | `my-finetuning-dataset` |
| `dataset.type` | Dataset type for validation | `chat-finetune-input` |
| `dataset.train_file` | Path to training JSONL file | `data/train.jsonl` |
| `dataset.eval_file` | Optional evaluation data file | `null` |
| `model.name` | Display name for the fine-tuned model | `my-finetuned-model` |
| `model.base_type` | Base model type to fine-tune | `BASE_TYPE_CHAT` |
| `hyperparameters.train_epochs` | Number of training epochs | `3` |
| `hyperparameters.learning_rate` | Learning rate | Cohere default |
| `hyperparameters.early_stopping_patience` | Epochs without improvement before stopping | `6` |
| `hyperparameters.lora_rank` | LoRA rank for parameter-efficient tuning | Cohere default |
| `hyperparameters.lora_target_modules` | Which layers to apply LoRA to | Cohere default |
| `monitoring.poll_interval` | Seconds between status checks | `30` |

### Override values from the command line

```bash
python scripts/finetune.py --config config/default.yaml \
  --set model.name=experiment-v2 \
  --set hyperparameters.train_epochs=5 \
  --set hyperparameters.learning_rate=0.0001
```

### Base Model Types

| Type | Use Case |
|------|----------|
| `BASE_TYPE_CHAT` | Conversational fine-tuning |
| `BASE_TYPE_GENERATIVE` | Text generation tasks |
| `BASE_TYPE_CLASSIFICATION` | Label classification |
| `BASE_TYPE_RERANK` | Document relevance ranking |

### LoRA Target Modules

| Module | Layers Affected |
|--------|----------------|
| `LORA_TARGET_MODULES_QV` | Query + Value attention |
| `LORA_TARGET_MODULES_QKVO` | Query + Key + Value + Output attention |
| `LORA_TARGET_MODULES_QKVO_FFN` | All attention + feed-forward |

---

## Data Format

Training data must be in JSONL format. Each line is a JSON object containing a conversation.

### Chat fine-tuning format

```json
{"messages": [{"role": "System", "content": "You are a helpful assistant."}, {"role": "User", "content": "What is machine learning?"}, {"role": "Chatbot", "content": "Machine learning is a subset of AI..."}]}
```

**Roles:** `System` (optional), `User`, `Chatbot`

Generate sample data to see the format:

```bash
python scripts/generate_sample_data.py --output data/sample_train.jsonl
```

---

## Detailed Usage

### Step-by-Step Guide

**1. Prepare your training data** in JSONL format with the correct schema for your dataset type.

**2. Run the full pipeline:**
```bash
python scripts/finetune.py --config config/default.yaml
```

**3. Or run individual stages:**

Upload only (get a dataset ID for later):
```bash
# The finetune script handles this, but you can also use the SDK directly
python -c "
import cohere, os
client = cohere.Client(api_key=os.environ['CO_API_KEY'])
resp = client.datasets.create(name='my-data', type='chat-finetune-input', data=open('data/train.jsonl','rb'))
print(f'Dataset ID: {resp.id}')
"
```

Submit with an existing dataset:
```bash
python scripts/finetune.py --config config/default.yaml --dataset-id <DATASET_ID>
```

Submit without waiting:
```bash
python scripts/finetune.py --config config/default.yaml --skip-monitoring
```

Monitor a running job:
```bash
python scripts/monitor.py --model-id <MODEL_ID>
python scripts/monitor.py --model-id <MODEL_ID> --wait --events --metrics
```

Test the fine-tuned model:
```bash
python scripts/test_model.py --model-id <MODEL_ID> --message "Hello, how are you?"
python scripts/test_model.py --model-id <MODEL_ID> --interactive
python scripts/test_model.py --model-id <MODEL_ID> --message "Hello" --stream
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `CO_API_KEY` | Cohere API key (preferred) |
| `COHERE_API_KEY` | Alternative API key variable |

---

## References

- [Cohere Python SDK](https://github.com/cohere-ai/cohere-python) — Source SDK this workflow is built on
- [Cohere Fine-tuning Guide](https://docs.cohere.com/docs/chat-fine-tuning) — Official documentation
- [Cohere API Reference](https://docs.cohere.com/reference/about) — Full API reference
- [Cohere Dashboard](https://dashboard.cohere.com) — Manage API keys, datasets, and models

---

## License

MIT
