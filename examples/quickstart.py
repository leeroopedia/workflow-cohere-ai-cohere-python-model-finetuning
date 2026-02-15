#!/usr/bin/env python3
"""
Quickstart: Cohere model fine-tuning in a single script.

This example demonstrates the complete fine-tuning workflow using the
Cohere Python SDK, from dataset upload through inference with the
fine-tuned model.

Prerequisites:
    pip install cohere
    export CO_API_KEY="your-api-key"
"""

import os
import time

import cohere
from cohere.finetuning.finetuning import (
    BaseModel,
    FinetunedModel,
    Hyperparameters,
    Settings,
)


def main():
    # Initialize client
    api_key = os.environ.get("CO_API_KEY")
    if not api_key:
        raise ValueError("Set the CO_API_KEY environment variable")

    client = cohere.Client(api_key=api_key)
    client_v2 = cohere.ClientV2(api_key=api_key)

    # ----------------------------------------------------------------
    # Step 1: Upload training dataset
    # ----------------------------------------------------------------
    # The training file should be JSONL with chat conversations.
    # Each line: {"messages": [{"role": "System", "content": "..."}, ...]}
    print("Step 1: Uploading training dataset ...")

    dataset_response = client.datasets.create(
        name="quickstart-finetune-dataset",
        type="chat-finetune-input",
        data=open("data/train.jsonl", "rb"),
        skip_malformed_input=True,
    )
    print(f"  Dataset ID: {dataset_response.id}")

    # Wait for server-side validation
    validated = client.wait(dataset_response)
    print(f"  Validation status: {validated.dataset.validation_status}")

    # ----------------------------------------------------------------
    # Step 2: Configure fine-tuning settings
    # ----------------------------------------------------------------
    print("\nStep 2: Configuring fine-tuning settings ...")

    finetuned_model = FinetunedModel(
        name="quickstart-finetuned-model",
        settings=Settings(
            base_model=BaseModel(base_type="BASE_TYPE_CHAT"),
            dataset_id=dataset_response.id,
            hyperparameters=Hyperparameters(
                train_epochs=3,
                early_stopping_patience=6,
                early_stopping_threshold=0.01,
            ),
        ),
    )

    # ----------------------------------------------------------------
    # Step 3: Submit fine-tuning job
    # ----------------------------------------------------------------
    print("\nStep 3: Submitting fine-tuning job ...")

    create_response = client.finetuning.create_finetuned_model(
        request=finetuned_model,
    )
    model_id = create_response.finetuned_model.id
    print(f"  Model ID: {model_id}")
    print(f"  Status: {create_response.finetuned_model.status}")

    # ----------------------------------------------------------------
    # Step 4: Monitor training progress
    # ----------------------------------------------------------------
    print("\nStep 4: Monitoring training progress ...")

    while True:
        status_response = client.finetuning.get_finetuned_model(model_id)
        status = status_response.finetuned_model.status
        print(f"  Status: {status}")

        if status in ("STATUS_READY", "STATUS_FAILED", "STATUS_DELETED"):
            break

        time.sleep(30)

    if status != "STATUS_READY":
        print(f"Training ended with status: {status}")
        return

    # Print training events
    events = client.finetuning.list_events(finetuned_model_id=model_id)
    for event in events.events or []:
        print(f"  Event: {event.status} at {event.created_at}")

    # ----------------------------------------------------------------
    # Step 5: Use the fine-tuned model
    # ----------------------------------------------------------------
    print("\nStep 5: Testing the fine-tuned model ...")

    response = client_v2.chat(
        model=model_id,
        messages=[
            {"role": "user", "content": "Hello! How can you help me today?"},
        ],
    )

    response_text = ""
    for block in response.message.content:
        if hasattr(block, "text"):
            response_text += block.text

    print(f"  Response: {response_text}")
    print(f"  Finish reason: {response.finish_reason}")

    print(f"\nDone! Your fine-tuned model ID: {model_id}")


if __name__ == "__main__":
    main()
