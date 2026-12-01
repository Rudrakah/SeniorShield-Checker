"""Application configuration loaded from environment variables or .env."""

from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the SeniorShield SMS & WhatsApp scam detector."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Inference mode:
    # - "demo": Built-in deterministic simulator for UI preview before HF model is ready
    # - "hf_api": Queries Hugging Face Serverless Inference / Router API
    # - "local_peft": Loads base model + PEFT LoRA adapter locally via transformers + peft
    inference_mode: Literal["demo", "hf_api", "local_peft"] = "demo"

    # Replace with your exported Hugging Face adapter/model repo ID (e.g. "your-user/seniorshield-qwen-1.5b")
    finetuned_model_id: str = "APNA_HUGGINGFACE_MODEL_ID_YAHAN_DALEIN"
    # Base model used for comparison and local PEFT loading
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"

    hf_token: str = ""
    hf_api_base_url: str = "https://router.huggingface.co/hf-inference/models"
    max_new_tokens: int = 160
    request_timeout_seconds: float = 45.0


settings = Settings()
