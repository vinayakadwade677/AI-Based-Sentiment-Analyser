"""
nlpmodel.py
-----------
AI / NLP engine.  Loads facebook/blenderbot-400M-distill (a lightweight,
conversational transformer) and exposes a single `generate_response` function.

BlenderBot is chosen over DialoGPT-medium because it is purpose-built for
open-domain dialogue and produces more coherent multi-turn responses out of
the box, while being small enough to load on CPU.
"""

import logging
import os
import re
import threading
from typing import Optional

# Suppress noisy tokenizer / TF warnings before any HF import
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import BlenderbotForConditionalGeneration, BlenderbotTokenizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("CHATBOT_MODEL", "facebook/blenderbot-400M-distill")

_tokenizer: Optional[BlenderbotTokenizer] = None
_model: Optional[BlenderbotForConditionalGeneration] = None
_load_lock = threading.Lock()
_is_loaded = threading.Event()
_load_error: Optional[str] = None

# Generation hyper-parameters
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "128"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "4"))
NO_REPEAT_NGRAM = int(os.getenv("NO_REPEAT_NGRAM", "3"))


# ---------------------------------------------------------------------------
# Pre-processing helpers
# ---------------------------------------------------------------------------
def _preprocess(text: str) -> str:
    """Normalise whitespace and strip leading/trailing spaces."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Model loading  (runs in a background thread at startup)
# ---------------------------------------------------------------------------
def _load_model() -> None:
    """Download/cache and instantiate the tokenizer + model."""
    global _tokenizer, _model, _load_error

    try:
        logger.info("[NLP] Loading tokenizer for '%s' …", MODEL_NAME)
        tokenizer = BlenderbotTokenizer.from_pretrained(MODEL_NAME)

        logger.info("[NLP] Loading model weights for '%s' …", MODEL_NAME)
        model = BlenderbotForConditionalGeneration.from_pretrained(MODEL_NAME)
        model.eval()  # Put in inference mode

        with _load_lock:
            _tokenizer = tokenizer
            _model = model

        logger.info("[NLP] Model '%s' loaded and ready.", MODEL_NAME)
    except Exception as exc:  # noqa: BLE001
        _load_error = str(exc)
        logger.exception("[NLP] Failed to load model: %s", exc)
    finally:
        _is_loaded.set()  # Always signal, even on failure


def start_model_loading() -> None:
    """Kick off model loading in a daemon thread so Flask starts immediately."""
    thread = threading.Thread(target=_load_model, daemon=True, name="ModelLoader")
    thread.start()
    logger.info("[NLP] Model loading started in background thread.")


def wait_for_model(timeout: float = 300.0) -> bool:
    """Block until the model is ready (or timeout expires).  Returns True on success."""
    return _is_loaded.wait(timeout=timeout)


def is_model_ready() -> bool:
    """Non-blocking check: has the model finished loading without errors?"""
    return _is_loaded.is_set() and _load_error is None


# ---------------------------------------------------------------------------
# Response generation
# ---------------------------------------------------------------------------
def generate_response(user_message: str, max_wait: float = 120.0) -> str:
    """
    Generate a bot response for *user_message*.

    Parameters
    ----------
    user_message:
        Raw text from the user.
    max_wait:
        Seconds to wait for the model if it is still loading.

    Returns
    -------
    str
        The bot's reply, or a graceful error message.
    """
    if not _is_loaded.is_set():
        # Give the model extra time on the very first request
        logger.info("[NLP] Model not yet ready — waiting up to %.0fs …", max_wait)
        _is_loaded.wait(timeout=max_wait)

    if _load_error:
        return (
            "I'm sorry, I'm having trouble loading my language model right now. "
            "Please try again in a moment."
        )

    if _model is None or _tokenizer is None:
        return "The AI engine is still initialising. Please retry in a few seconds."

    cleaned = _preprocess(user_message)
    if not cleaned:
        return "Please enter a message so I can help you!"

    try:
        with _load_lock:
            inputs = _tokenizer(
                [cleaned],
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            reply_ids = _model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
                early_stopping=True,
            )
            response: str = _tokenizer.batch_decode(
                reply_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )[0].strip()

        return response if response else "I'm not sure how to respond to that."

    except Exception as exc:  # noqa: BLE001
        logger.exception("[NLP] Error during generation: %s", exc)
        return "I encountered an error while generating a response. Please try again."
