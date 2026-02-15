#!/usr/bin/env python3
"""
Run the full Cohere model fine-tuning workflow.

Executes all five steps of the fine-tuning pipeline:
  1. Upload and validate the training dataset
  2. Configure fine-tuning settings and hyperparameters
  3. Submit the fine-tuning job
  4. Monitor training until completion
  5. (Optional) Test the fine-tuned model with a sample prompt

Usage:
    python scripts/finetune.py --config config/default.yaml
    python scripts/finetune.py --config config/default.yaml --set model.name=my-model
    python scripts/finetune.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cohere

from src.config_loader import load_config
from src.data.dataset_manager import upload_dataset
from src.inference.chat import chat
from src.monitoring.tracker import print_training_summary, wait_for_completion
from src.training.trainer import build_finetuned_model, create_finetuning_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_set_args(set_args: list) -> dict:
    """Parse --set key=value arguments into a dictionary."""
    overrides = {}
    for item in set_args or []:
        if "=" not in item:
            raise ValueError(f"Invalid --set format: '{item}'. Expected key=value")
        key, value = item.split("=", 1)
        # Attempt type conversion
        if value.lower() == "true":
            value = True
        elif value.lower() == "false":
            value = False
        elif value.lower() == "null" or value.lower() == "none":
            value = None
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass  # keep as string
        overrides[key] = value
    return overrides


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        dest="overrides",
        help="Override config values (e.g. --set model.name=my-model hyperparameters.train_epochs=5)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Cohere API key (defaults to CO_API_KEY env var)",
    )
    parser.add_argument(
        "--skip-monitoring",
        action="store_true",
        help="Submit the job and exit without waiting for completion",
    )
    parser.add_argument(
        "--test-prompt",
        default=None,
        help="If set, test the fine-tuned model with this prompt after training",
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="Use an existing dataset ID instead of uploading a new one",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    if args.overrides:
        from src.config_loader import apply_overrides
        overrides = parse_set_args(args.overrides)
        config = apply_overrides(config, overrides)

    # Initialize Cohere client
    api_key = args.api_key or os.environ.get("CO_API_KEY") or os.environ.get("COHERE_API_KEY")
    if not api_key:
        logger.error("No API key provided. Set CO_API_KEY env var or use --api-key")
        sys.exit(1)

    client = cohere.Client(api_key=api_key)
    client_v2 = cohere.ClientV2(api_key=api_key)

    # Step 1: Upload dataset (or use existing)
    if args.dataset_id:
        dataset_id = args.dataset_id
        logger.info("Using existing dataset: %s", dataset_id)
    else:
        dataset_cfg = config.get("dataset", {})
        dataset_id = upload_dataset(
            client=client,
            name=dataset_cfg.get("name", "finetune-dataset"),
            dataset_type=dataset_cfg.get("type", "chat-finetune-input"),
            train_file=dataset_cfg.get("train_file", "data/train.jsonl"),
            eval_file=dataset_cfg.get("eval_file"),
            skip_malformed_input=dataset_cfg.get("skip_malformed_input", True),
        )

    # Step 2 & 3: Configure and create fine-tuning job
    model_cfg = config.get("model", {})
    hp_cfg = config.get("hyperparameters", {})

    finetuned_model = build_finetuned_model(
        model_name=model_cfg.get("name", "my-finetuned-model"),
        base_type=model_cfg.get("base_type", "BASE_TYPE_CHAT"),
        dataset_id=dataset_id,
        hyperparameters_config=hp_cfg,
    )

    model_id = create_finetuning_job(client, finetuned_model)
    print(f"\nFine-tuning job submitted. Model ID: {model_id}")

    if args.skip_monitoring:
        print("Skipping monitoring (--skip-monitoring). Use the model ID to check status later.")
        print(f"  Model ID: {model_id}")
        return

    # Step 4: Monitor training progress
    monitoring_cfg = config.get("monitoring", {})
    status = wait_for_completion(
        client=client,
        model_id=model_id,
        poll_interval=monitoring_cfg.get("poll_interval", 30),
        timeout=monitoring_cfg.get("timeout"),
    )

    print_training_summary(client, model_id)
    print(f"Fine-tuning complete! Model ID: {model_id} (status: {status})")

    # Step 5: Optional inference test
    if args.test_prompt:
        print(f"\nTesting fine-tuned model with prompt: {args.test_prompt!r}")
        response = chat(
            client=client_v2,
            model_id=model_id,
            message=args.test_prompt,
        )
        print(f"\nModel response:\n{response}")


if __name__ == "__main__":
    main()
