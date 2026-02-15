#!/usr/bin/env python3
"""
Monitor an existing Cohere fine-tuning job.

Check the status, view training events, and inspect step-level metrics
for a fine-tuning job that has already been submitted.

Usage:
    python scripts/monitor.py --model-id <MODEL_ID>
    python scripts/monitor.py --model-id <MODEL_ID> --wait
    python scripts/monitor.py --model-id <MODEL_ID> --events
    python scripts/monitor.py --model-id <MODEL_ID> --metrics
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cohere

from src.monitoring.tracker import (
    get_model_status,
    list_training_events,
    list_training_metrics,
    print_training_summary,
    wait_for_completion,
)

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
        help="The fine-tuned model ID to monitor",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Cohere API key (defaults to CO_API_KEY env var)",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for training to complete (blocking)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=30.0,
        help="Seconds between status checks when waiting (default: 30)",
    )
    parser.add_argument(
        "--events",
        action="store_true",
        help="Show training lifecycle events",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Show training step metrics",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Show full training summary",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("CO_API_KEY") or os.environ.get("COHERE_API_KEY")
    if not api_key:
        logger.error("No API key provided. Set CO_API_KEY env var or use --api-key")
        sys.exit(1)

    client = cohere.Client(api_key=api_key)

    # Show current status
    status = get_model_status(client, args.model_id)
    print(f"Model {args.model_id} — Status: {status}")

    if args.events:
        events = list_training_events(client, args.model_id)
        print(f"\nTraining Events ({len(events)}):")
        for event in events:
            timestamp = getattr(event, "created_at", "N/A")
            event_status = getattr(event, "status", "N/A")
            print(f"  [{timestamp}] {event_status}")

    if args.metrics:
        metrics = list_training_metrics(client, args.model_id)
        print(f"\nTraining Step Metrics ({len(metrics)} steps):")
        for metric in metrics:
            step = getattr(metric, "step_number", "?")
            created = getattr(metric, "created_at", "")
            metric_values = getattr(metric, "metrics", {})
            print(f"  Step {step} ({created}): {metric_values}")

    if args.summary:
        print_training_summary(client, args.model_id)

    if args.wait:
        print("\nWaiting for training to complete ...")
        final_status = wait_for_completion(
            client=client,
            model_id=args.model_id,
            poll_interval=args.poll_interval,
        )
        print(f"\nTraining finished with status: {final_status}")
        print_training_summary(client, args.model_id)


if __name__ == "__main__":
    main()
