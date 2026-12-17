"""Configuration settings for the LLM PMID Checker system."""
import json
import os
from pathlib import Path
from typing import Any, Optional, List, Dict
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


DEFAULT_VLLM_MODELS = [
    "gpt-oss-20b-vllm",
    "gpt-oss-120b-vllm",
]

# Per-model settings: model_profiles/<served model name>.json. A model without a
# file uses the defaults below, which are the settings used for gpt-oss.
MODEL_PROFILE_DIR = Path(__file__).resolve().parent.parent / "model_profiles"
DEFAULT_MODEL_PROFILE: Dict[str, Any] = {
    "temperature": 0.1,
    "top_p": 0.95,
    "max_tokens": 4096,          # includes the model's reasoning
    "request_timeout": 180,      # seconds
    "ask_for_think_tags": True,  # False for models that reason natively
    "extra_body": {},            # passed to vLLM as is, e.g. top_k, chat_template_kwargs
}


def profiled_models() -> List[str]:
    """Names of the models that have a profile file."""
    return sorted(p.stem for p in MODEL_PROFILE_DIR.glob("*.json"))


def load_model_profile(model: str) -> Dict[str, Any]:
    """Return the settings for a model: its profile file on top of the defaults."""
    path = MODEL_PROFILE_DIR / f"{model}.json"
    profile = json.loads(path.read_text()) if path.exists() else {}
    return {**DEFAULT_MODEL_PROFILE, **profile}


class Settings(BaseModel):
    """Application settings."""
    
    # vLLM configuration
    vllm_base_url: str = os.getenv("VLLM_BASE_URL", "http://localhost:8000")
    vllm_model_urls: Dict[str, str] = Field(default_factory=dict)
    
    # Available vLLM models (comma-separated list from .env)
    available_vllm_models: List[str] = Field(default_factory=list)
    
    # Combined list of all available models
    available_models: List[str] = Field(default_factory=list)
    
    # Default model (first model in available_models)
    default_model: str = ""
    
    # NCBI E-utilities configuration
    ncbi_email: Optional[str] = os.getenv("NCBI_EMAIL")
    ncbi_api_key: Optional[str] = os.getenv("NCBI_API_KEY")
    
    # Show the LLM the article title together with the abstract (main.py --include_title)
    include_title: bool = False

    # Request settings
    max_retries: int = 3

    # Batch processing settings
    max_concurrent_requests: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", "5"))

    def __init__(self, **data):
        super().__init__(**data)

        # Load available vLLM models from environment
        vllm_models_env = os.getenv("AVAILABLE_VLLM_MODELS")
        if not self.available_vllm_models:
            if vllm_models_env:
                parsed_models = [model.strip() for model in vllm_models_env.split(",") if model.strip()]
                self.available_vllm_models = parsed_models if parsed_models else list(DEFAULT_VLLM_MODELS)
            else:
                self.available_vllm_models = list(DEFAULT_VLLM_MODELS) + profiled_models()
        
        # Parse per-model vLLM URLs: "model1=url1,model2=url2"
        vllm_urls_env = os.getenv("VLLM_MODEL_URLS", "")
        if vllm_urls_env and not self.vllm_model_urls:
            for pair in vllm_urls_env.split(","):
                pair = pair.strip()
                if "=" in pair:
                    name, url = pair.split("=", 1)
                    self.vllm_model_urls[name.strip()] = url.strip()
        
        self.available_models = list(self.available_vllm_models)
        
        # Set default model to first available model
        self.default_model = self.available_models[0] if self.available_models else ""
    
    def get_vllm_url(self, model: str) -> str:
        """Get the base URL for a specific vLLM model.
        
        Falls back to the default vllm_base_url if no per-model URL is configured.
        """
        return self.vllm_model_urls.get(model, self.vllm_base_url)
    
    def validate_model(self, model: str) -> str:
        """Validate that a model name is in the available models list.
        
        Args:
            model: Model name to validate
            
        Returns:
            The validated model name
            
        Raises:
            ValueError: If model is not in available_models
        """
        if not model:
            raise ValueError("Model name cannot be empty")
        
        if model not in self.available_models:
            raise ValueError(
                f"Model '{model}' is not available. "
                f"Available vLLM models: {', '.join(self.available_vllm_models)}. "
                f"Please check your AVAILABLE_VLLM_MODELS environment variable in .env or update your model selection."
            )
        
        return model

# Global settings instance
settings = Settings()
