"""
Dataset preparation and upload for Cohere fine-tuning.

Handles uploading training data files to the Cohere platform, waiting for
server-side validation, and verifying dataset readiness before fine-tuning.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cohere

logger = logging.getLogger(__name__)

# Required JSONL format for chat fine-tuning datasets
CHAT_FINETUNE_SCHEMA = {
    "required_fields": ["messages"],
    "message_roles": ["System", "User", "Chatbot"],
}


def validate_jsonl_file(filepath: str) -> List[Dict[str, Any]]:
    """Validate that a JSONL file is well-formed and return parsed rows.

    Args:
        filepath: Path to the JSONL file.

    Returns:
        List of parsed JSON objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If any line is not valid JSON.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Training data file not found: {filepath}")

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {line_num} of {filepath}: {e}"
                )

    if not rows:
        raise ValueError(f"Training data file is empty: {filepath}")

    logger.info("Validated %d rows from %s", len(rows), filepath)
    return rows


def upload_dataset(
    client: cohere.Client,
    name: str,
    dataset_type: str,
    train_file: str,
    eval_file: Optional[str] = None,
    skip_malformed_input: bool = True,
    timeout: Optional[float] = None,
) -> str:
    """Upload a training dataset to Cohere and wait for validation.

    Args:
        client: Initialized Cohere client.
        name: Display name for the dataset.
        dataset_type: Type of dataset (e.g. 'chat-finetune-input').
        train_file: Path to the training data JSONL file.
        eval_file: Optional path to evaluation data JSONL file.
        skip_malformed_input: Whether to skip bad rows instead of failing.
        timeout: Maximum seconds to wait for validation (None = unlimited).

    Returns:
        The dataset ID assigned by Cohere.

    Raises:
        FileNotFoundError: If a data file does not exist.
        Exception: If dataset validation fails on the server.
    """
    train_path = Path(train_file)
    if not train_path.exists():
        raise FileNotFoundError(f"Training file not found: {train_file}")

    logger.info("Uploading dataset '%s' from %s ...", name, train_file)

    create_kwargs: Dict[str, Any] = {
        "name": name,
        "type": dataset_type,
        "data": open(train_path, "rb"),
        "skip_malformed_input": skip_malformed_input,
    }

    if eval_file:
        eval_path = Path(eval_file)
        if not eval_path.exists():
            raise FileNotFoundError(f"Eval file not found: {eval_file}")
        create_kwargs["eval_data"] = open(eval_path, "rb")

    response = client.datasets.create(**create_kwargs)
    dataset_id = response.id
    logger.info("Dataset created with ID: %s — waiting for validation ...", dataset_id)

    # Poll until the dataset passes validation
    wait_kwargs: Dict[str, Any] = {}
    if timeout is not None:
        wait_kwargs["timeout"] = timeout

    result = client.wait(response, **wait_kwargs)
    logger.info(
        "Dataset %s validated successfully (status: %s)",
        dataset_id,
        result.dataset.validation_status if hasattr(result, "dataset") else "ok",
    )

    return dataset_id


def generate_sample_data(output_path: str, num_examples: int = 10) -> str:
    """Generate a sample chat fine-tuning JSONL file for testing.

    Creates a minimal dataset in the format expected by Cohere's
    chat-finetune-input dataset type.

    Args:
        output_path: Where to write the sample JSONL file.
        num_examples: Number of example conversations to generate.

    Returns:
        The output file path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    examples = []
    for i in range(num_examples):
        example = {
            "messages": [
                {
                    "role": "System",
                    "content": "You are a helpful assistant.",
                },
                {
                    "role": "User",
                    "content": f"What is example number {i + 1}?",
                },
                {
                    "role": "Chatbot",
                    "content": f"This is example number {i + 1} in the training dataset.",
                },
            ]
        }
        examples.append(example)

    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")

    logger.info("Generated %d sample examples at %s", num_examples, output_path)
    return output_path
