# app/config/llm_router.py

import time
import logging
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from typing import Generator
from langchain_core.tracers.context import tracing_v2_enabled
from langsmith import traceable


load_dotenv()

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# GEMINI CIRCUIT BREAKER
#
# If Gemini quota fails,
# temporarily disable Gemini
# and use Ollama directly.
# ─────────────────────────────────────────

GEMINI_DISABLED_UNTIL = 0
ACTIVE_PROVIDER = "gemini"
# ─────────────────────────────────────────
# CUSTOM EXCEPTION
# Callers can catch LLMUnavailableError
# instead of getting a confusing string back
# ─────────────────────────────────────────

class LLMUnavailableError(Exception):
    """Raised when both Gemini and Ollama are unreachable."""
    pass


# ─────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────

gemini = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    request_timeout=30,      # hard timeout — don't hang forever
)

local_llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    timeout=60,              # Ollama needs more time — model may be loading
)


# ─────────────────────────────────────────
# RETRY HELPER
#
# Theory: exponential backoff means each
# retry waits 2x longer than the last.
# This prevents hammering the API when it's
# already under load (which makes 429s worse).
#
# Wait schedule: 1s → 2s → 4s
# ─────────────────────────────────────────

def _invoke_with_retry(
    model,
    prompt: str,
    model_name: str,
    max_attempts: int = 3,
    base_wait: float = 1.0,
) -> str:
    """
    Invoke a LangChain chat model with exponential backoff retry.

    Args:
        model        — ChatGoogleGenerativeAI or ChatOllama instance
        prompt       — prompt string to send
        model_name   — used only for log messages ("Gemini" / "Ollama")
        max_attempts — how many times to try before giving up
        base_wait    — starting wait in seconds; doubles each attempt

    Returns:
        response.content string

    Raises:
        Exception — re-raises last exception after all retries exhausted
    """
    last_exception = None

    for attempt in range(1, max_attempts + 1):
        try:
            start = time.time()
            logger.info(f"🚀 {model_name} attempt {attempt}/{max_attempts}")

            response = model.invoke(prompt)

            elapsed = time.time() - start
            logger.info(f"✅ {model_name} success in {elapsed:.2f}s")
            return response.content

        except Exception as e:
            last_exception = e
            error_str = str(e)

            global GEMINI_DISABLED_UNTIL
            # Gemini quota exceeded
            if (
                model_name == "Gemini"
                and ("RESOURCE_EXHAUSTED" in error_str or "429" in error_str)
            ):

                logger.error("❌ Gemini quota exceeded")
                # Disable Gemini for 5 minutes
                GEMINI_DISABLED_UNTIL = time.time() + 300
                logger.warning(
                    "⚡ Gemini disabled for 5 minutes"
                )
                raise e
            

            # Detect rate limit vs other errors for better logging
            if "429" in error_str or "rate" in error_str.lower():
                logger.warning(f"⏱️  {model_name} rate limited (attempt {attempt}): {error_str[:80]}")
            elif "timeout" in error_str.lower():
                logger.warning(f"⏱️  {model_name} timed out (attempt {attempt})")
            else:
                logger.warning(f"❌ {model_name} error (attempt {attempt}): {error_str[:80]}")

            # Don't wait after the last attempt — just raise
            if attempt < max_attempts:
                wait = base_wait * (2 ** (attempt - 1))   # 1s, 2s, 4s
                logger.info(f"⏳ Waiting {wait:.1f}s before retry...")
                time.sleep(wait)

    raise last_exception


# ─────────────────────────────────────────
# PUBLIC INTERFACE
# ─────────────────────────────────────────
@traceable(name="LLM Router") # LangSmith trace for all LLM calls
def call_llm(prompt: str) -> str:
    """
    Call LLM with automatic retry and fallback.
    Tries Gemini first, falls back to Ollama.
    Raises LLMUnavailableError if both fail.
    """                                           # ← docstring FIRST
    global GEMINI_DISABLED_UNTIL
    now = time.time()

    if now < GEMINI_DISABLED_UNTIL:
        print("⚡ USING OLLAMA DIRECTLY")
        logger.warning("⚡ Gemini temporarily disabled — using Ollama directly")
        return _invoke_with_retry(local_llm, prompt, "Ollama", max_attempts=1)

    try:
        print("🚀 TRYING GEMINI")
        return _invoke_with_retry(gemini, prompt, "Gemini", max_attempts=1)
    except Exception as gemini_error:
        logger.error(f"❌ Gemini failed: {gemini_error}")

    try:
        return _invoke_with_retry(local_llm, prompt, "Ollama", max_attempts=2, base_wait=2.0)
    except Exception as ollama_error:
        logger.error(f"❌ Ollama also failed: {ollama_error}")

    raise LLMUnavailableError("Both Gemini and Ollama are unavailable.")


def get_gemini_model():
    """
    Return the raw Gemini model instance.
    Used by tool_agent for .bind_tools() — function calling
    requires the model object directly, not call_llm().
    """
    return gemini

# Everything else (call_llm, _invoke_with_retry, etc.) stays unchanged


def stream_llm(prompt: str) -> Generator[str, None, None]:
    """
    Stream LLM response token by token.
    Tries Gemini first, falls back to Ollama.
    Raises LLMUnavailableError if both fail.
    """                                           # ← docstring FIRST
    global GEMINI_DISABLED_UNTIL
    now = time.time()

    if now < GEMINI_DISABLED_UNTIL:
        logger.warning("⚡ Gemini streaming disabled — using Ollama")
        for chunk in local_llm.stream(prompt):
            if chunk.content:
                yield chunk.content
        return

    try:
        for chunk in gemini.stream(prompt):
            if chunk.content:
                yield chunk.content
        return
    except Exception as gemini_err:
        logger.warning(f"⚠️ Gemini stream failed: {gemini_err} — trying Ollama")

    try:
        for chunk in local_llm.stream(prompt):
            if chunk.content:
                yield chunk.content
        return
    except Exception as ollama_err:
        logger.error(f"❌ Ollama stream also failed: {ollama_err}")

    raise LLMUnavailableError("Both Gemini and Ollama failed to stream.")

