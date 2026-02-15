"""
Training progress monitoring for Cohere fine-tuning jobs.

Provides polling-based monitoring of fine-tuning status, training events,
and step-level metrics (loss, accuracy).
"""

import logging
import time
from typing import Optional

import cohere

logger = logging.getLogger(__name__)

# Terminal statuses for a fine-tuning job
READY_STATUSES = {"STATUS_READY"}
FAILED_STATUSES = {"STATUS_FAILED", "STATUS_DELETED"}
TERMINAL_STATUSES = READY_STATUSES | FAILED_STATUSES


def get_model_status(client: cohere.Client, model_id: str) -> str:
    """Get the current status of a fine-tuned model.

    Args:
        client: Initialized Cohere client.
        model_id: The fine-tuned model ID.

    Returns:
        Status string (e.g. 'STATUS_FINETUNING', 'STATUS_READY').
    """
    response = client.finetuning.get_finetuned_model(model_id)
    return response.finetuned_model.status


def list_training_events(
    client: cohere.Client,
    model_id: str,
    page_size: int = 50,
) -> list:
    """List lifecycle events for a fine-tuning job.

    Args:
        client: Initialized Cohere client.
        model_id: The fine-tuned model ID.
        page_size: Number of events to fetch per page.

    Returns:
        List of event objects with timestamps and descriptions.
    """
    response = client.finetuning.list_events(
        finetuned_model_id=model_id,
        page_size=page_size,
    )
    return response.events if hasattr(response, "events") else []


def list_training_metrics(
    client: cohere.Client,
    model_id: str,
    page_size: int = 50,
) -> list:
    """List training step metrics for a fine-tuning job.

    Args:
        client: Initialized Cohere client.
        model_id: The fine-tuned model ID.
        page_size: Number of metric entries to fetch per page.

    Returns:
        List of step metric objects with loss values.
    """
    response = client.finetuning.list_training_step_metrics(
        finetuned_model_id=model_id,
        page_size=page_size,
    )
    return response.step_metrics if hasattr(response, "step_metrics") else []


def wait_for_completion(
    client: cohere.Client,
    model_id: str,
    poll_interval: float = 30.0,
    timeout: Optional[float] = None,
) -> str:
    """Poll until a fine-tuning job reaches a terminal status.

    Logs status updates at each polling interval and prints recent events.

    Args:
        client: Initialized Cohere client.
        model_id: The fine-tuned model ID.
        poll_interval: Seconds between status checks.
        timeout: Maximum seconds to wait (None = unlimited).

    Returns:
        Final status string.

    Raises:
        TimeoutError: If timeout is reached before training completes.
        RuntimeError: If training fails or the model is deleted.
    """
    start_time = time.time()
    last_status = None

    logger.info("Monitoring fine-tuning job %s ...", model_id)

    while True:
        status = get_model_status(client, model_id)

        if status != last_status:
            logger.info("Status: %s", status)
            last_status = status

        if status in TERMINAL_STATUSES:
            break

        if timeout is not None:
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                raise TimeoutError(
                    f"Fine-tuning timed out after {elapsed:.0f}s "
                    f"(last status: {status})"
                )

        time.sleep(poll_interval)

    elapsed = time.time() - start_time
    logger.info(
        "Fine-tuning completed in %.1f seconds with status: %s",
        elapsed,
        status,
    )

    if status in FAILED_STATUSES:
        raise RuntimeError(
            f"Fine-tuning job {model_id} ended with status: {status}"
        )

    return status


def print_training_summary(client: cohere.Client, model_id: str) -> None:
    """Print a summary of training events and final metrics.

    Args:
        client: Initialized Cohere client.
        model_id: The fine-tuned model ID.
    """
    events = list_training_events(client, model_id)
    metrics = list_training_metrics(client, model_id)

    print(f"\n{'='*60}")
    print(f"Training Summary for model: {model_id}")
    print(f"{'='*60}")

    if events:
        print(f"\nLifecycle Events ({len(events)}):")
        for event in events:
            timestamp = getattr(event, "created_at", "N/A")
            status = getattr(event, "status", "N/A")
            print(f"  [{timestamp}] {status}")

    if metrics:
        print(f"\nTraining Metrics ({len(metrics)} steps recorded):")
        # Show last few steps
        recent = metrics[-5:] if len(metrics) > 5 else metrics
        for metric in recent:
            step = getattr(metric, "step_number", "?")
            created = getattr(metric, "created_at", "")
            # Metrics may contain various fields depending on the model
            metric_values = getattr(metric, "metrics", {})
            print(f"  Step {step} ({created}): {metric_values}")
    else:
        print("\nNo step-level metrics available.")

    print(f"{'='*60}\n")
