#!/usr/bin/env python3
"""
Test inference with a fine-tuned Cohere model.

Send chat messages to a fine-tuned model to verify it works as expected.
Supports both standard and streaming modes.

Usage:
    python scripts/test_model.py --model-id <MODEL_ID> --message "Hello, how are you?"
    python scripts/test_model.py --model-id <MODEL_ID> --message "Hello" --stream
    python scripts/test_model.py --model-id <MODEL_ID> --interactive
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cohere

from src.inference.chat import chat, chat_stream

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
        "--model-id",
        required=True,
        help="The fine-tuned model ID to use for inference",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Cohere API key (defaults to CO_API_KEY env var)",
    )
    parser.add_argument(
        "--message",
        default=None,
        help="Message to send to the model",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Optional system prompt",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive chat session",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("CO_API_KEY") or os.environ.get("COHERE_API_KEY")
    if not api_key:
        logger.error("No API key provided. Set CO_API_KEY env var or use --api-key")
        sys.exit(1)

    client = cohere.ClientV2(api_key=api_key)

    if args.interactive:
        print(f"Interactive chat with model: {args.model_id}")
        print("Type 'quit' or 'exit' to end the session.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if user_input.lower() in ("quit", "exit"):
                print("Goodbye!")
                break

            if not user_input:
                continue

            chat_fn = chat_stream if args.stream else chat
            print("Model: ", end="" if args.stream else "")
            response = chat_fn(
                client=client,
                model_id=args.model_id,
                message=user_input,
                system_prompt=args.system_prompt,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            if not args.stream:
                print(response)
            print()

    elif args.message:
        chat_fn = chat_stream if args.stream else chat
        if args.stream:
            print("Model: ", end="")
        response = chat_fn(
            client=client,
            model_id=args.model_id,
            message=args.message,
            system_prompt=args.system_prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if not args.stream:
            print(f"Model: {response}")

    else:
        parser.error("Either --message or --interactive is required")


if __name__ == "__main__":
    main()
