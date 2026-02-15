"""
Inference with a fine-tuned Cohere model.

Uses the standard Cohere V2 chat API with the fine-tuned model ID,
demonstrating that fine-tuned models are drop-in replacements for
base models in all inference endpoints.
"""

import logging
from typing import List, Optional

import cohere

logger = logging.getLogger(__name__)


def chat(
    client: cohere.ClientV2,
    model_id: str,
    message: str,
    system_prompt: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """Send a chat message to a fine-tuned model and return the response text.

    Args:
        client: Initialized Cohere V2 client.
        model_id: The fine-tuned model ID (from training).
        message: User message to send.
        system_prompt: Optional system prompt.
        temperature: Sampling temperature (default: model default).
        max_tokens: Maximum tokens to generate.

    Returns:
        The model's response text.
    """
    messages: List[dict] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": message})

    kwargs = {
        "model": model_id,
        "messages": messages,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    logger.info("Sending chat request to model %s ...", model_id)
    response = client.chat(**kwargs)

    # Extract text from the response
    response_text = ""
    if response.message and response.message.content:
        for block in response.message.content:
            if hasattr(block, "text"):
                response_text += block.text

    logger.info(
        "Received response (finish_reason=%s, tokens=%s)",
        response.finish_reason,
        response.usage if response.usage else "N/A",
    )
    return response_text


def chat_stream(
    client: cohere.ClientV2,
    model_id: str,
    message: str,
    system_prompt: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """Send a chat message and stream the response, printing tokens as they arrive.

    Args:
        client: Initialized Cohere V2 client.
        model_id: The fine-tuned model ID.
        message: User message to send.
        system_prompt: Optional system prompt.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.

    Returns:
        The complete response text.
    """
    messages: List[dict] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": message})

    kwargs = {
        "model": model_id,
        "messages": messages,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    logger.info("Starting streaming chat with model %s ...", model_id)
    full_text = ""

    for event in client.chat_stream(**kwargs):
        if event.type == "content-delta":
            delta_text = event.delta.message.content.text
            print(delta_text, end="", flush=True)
            full_text += delta_text
        elif event.type == "message-end":
            print()  # newline after stream completes

    return full_text
