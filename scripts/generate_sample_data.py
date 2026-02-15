#!/usr/bin/env python3
"""
Generate sample training data for Cohere chat fine-tuning.

Creates a JSONL file with example conversation pairs in the format
expected by Cohere's chat-finetune-input dataset type.

Usage:
    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --output data/train.jsonl --num-examples 50
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.dataset_manager import generate_sample_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        default="data/sample_train.jsonl",
        help="Output path for the sample JSONL file (default: data/sample_train.jsonl)",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=20,
        help="Number of sample conversation pairs to generate (default: 20)",
    )
    args = parser.parse_args()

    output_path = generate_sample_data(args.output, args.num_examples)
    print(f"Sample training data written to: {output_path}")
    print(f"  {args.num_examples} conversation examples in chat-finetune-input format")
    print(f"\nTo use this data, update your config:")
    print(f"  dataset.train_file: {output_path}")


if __name__ == "__main__":
    main()
