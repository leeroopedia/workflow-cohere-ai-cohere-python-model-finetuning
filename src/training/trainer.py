"""
Fine-tuning job configuration and creation.

Builds the FinetunedModel configuration from settings and hyperparameters,
then submits the fine-tuning job to Cohere's API.
"""

import logging
from typing import Any, Dict, Optional

import cohere
from cohere.finetuning.finetuning import (
    BaseModel,
    FinetunedModel,
    Hyperparameters,
    Settings,
)

logger = logging.getLogger(__name__)


def build_hyperparameters(config: Dict[str, Any]) -> Optional[Hyperparameters]:
    """Build a Hyperparameters object from a config dictionary.

    Only includes parameters that are explicitly set (non-None).

    Args:
        config: Dictionary of hyperparameter values. Keys correspond to
            Hyperparameters fields: train_epochs, learning_rate,
            train_batch_size, early_stopping_patience,
            early_stopping_threshold, lora_rank, lora_alpha,
            lora_target_modules.

    Returns:
        A Hyperparameters instance, or None if all values are None.
    """
    hp_fields = {}

    field_names = [
        "train_epochs",
        "learning_rate",
        "train_batch_size",
        "early_stopping_patience",
        "early_stopping_threshold",
        "lora_rank",
        "lora_alpha",
        "lora_target_modules",
    ]

    for field in field_names:
        value = config.get(field)
        if value is not None:
            hp_fields[field] = value

    if not hp_fields:
        return None

    logger.info("Hyperparameters: %s", hp_fields)
    return Hyperparameters(**hp_fields)


def build_finetuned_model(
    model_name: str,
    base_type: str,
    dataset_id: str,
    hyperparameters_config: Optional[Dict[str, Any]] = None,
    wandb_config: Optional[Dict[str, Any]] = None,
) -> FinetunedModel:
    """Build a FinetunedModel configuration for submission.

    Args:
        model_name: Display name for the fine-tuned model.
        base_type: Base model type (e.g. 'BASE_TYPE_CHAT').
        dataset_id: ID of the uploaded training dataset.
        hyperparameters_config: Optional dict of hyperparameter overrides.
        wandb_config: Optional Weights & Biases configuration dict.

    Returns:
        A configured FinetunedModel ready for submission.
    """
    base_model = BaseModel(base_type=base_type)

    hyperparameters = None
    if hyperparameters_config:
        hyperparameters = build_hyperparameters(hyperparameters_config)

    settings_kwargs: Dict[str, Any] = {
        "base_model": base_model,
        "dataset_id": dataset_id,
    }
    if hyperparameters is not None:
        settings_kwargs["hyperparameters"] = hyperparameters

    settings = Settings(**settings_kwargs)

    finetuned_model = FinetunedModel(
        name=model_name,
        settings=settings,
    )

    logger.info(
        "Built fine-tuning config: model=%s, base_type=%s, dataset=%s",
        model_name,
        base_type,
        dataset_id,
    )
    return finetuned_model


def create_finetuning_job(
    client: cohere.Client,
    finetuned_model: FinetunedModel,
) -> str:
    """Submit a fine-tuning job to Cohere.

    Args:
        client: Initialized Cohere client.
        finetuned_model: Configured FinetunedModel from build_finetuned_model().

    Returns:
        The fine-tuned model ID for monitoring and inference.
    """
    logger.info("Submitting fine-tuning job for model '%s' ...", finetuned_model.name)

    response = client.finetuning.create_finetuned_model(request=finetuned_model)
    model_id = response.finetuned_model.id
    status = response.finetuned_model.status

    logger.info("Fine-tuning job created: id=%s, status=%s", model_id, status)
    return model_id
