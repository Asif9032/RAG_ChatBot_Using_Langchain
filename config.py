"""
config.py
---------
Central configuration: file paths, environment variable loading, and
logging setup. Every other module imports from here so there's exactly
one place that knows about directory layout and secrets handling.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file in the project root, if present.
# Real environment variables (e.g. set by your shell or a deployment
# platform's secrets manager) always take precedence over .env values.
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "data" / "tmp"
LOCAL_VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_stores"

TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
class MissingAPIKeyError(Exception):
    """Raised when a required API key isn't set anywhere (env var or .env)."""


def get_api_key(key: str, required: bool = False) -> str | None:
    """
    Read an API key from the environment (populated from a real env var or
    a .env file via load_dotenv() above).

    Unlike the notebook's get_environment_variable(), this never calls
    getpass() to prompt interactively — a deployed app has no terminal to
    prompt on, and silently blocking on stdin is exactly the kind of bug
    that's invisible locally and fatal in production. Instead: return None
    (or raise, if required=True) and let the caller decide how to surface
    that to the user — e.g. app.py shows a friendly "enter your key in the
    sidebar" message instead.
    """
    value = os.environ.get(key)
    logger = get_logger(__name__)
    if value:
        logger.info("%s loaded.", key)
    elif required:
        raise MissingAPIKeyError(
            f"{key} is not set. Add it to a .env file or your environment, "
            "or enter it in the app's sidebar."
        )
    else:
        logger.warning("%s not found in environment.", key)
    return value


# Supported providers and the human-readable models available for each.
# Keeping this in one place means app.py's dropdowns and llm.py's
# instantiate_llm() never drift out of sync with each other.
SUPPORTED_LLM_MODELS = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", "gpt-3.5-turbo-0125", "gpt-4-turbo-preview"],
    "Google": ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"],
    "HuggingFace": ["mistralai/Mistral-7B-Instruct-v0.2"],
}

DEFAULT_CHUNK_SIZE = 1600
DEFAULT_CHUNK_OVERLAP = 200
