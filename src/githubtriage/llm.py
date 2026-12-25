import logging

import groq
from langchain_groq import ChatGroq

from githubtriage.config import settings

logger = logging.getLogger(__name__)


# Groq's two codes for "the model's reply didn't come back as the required
# tool call" (the second found in the slice 8 eval, the same failure).
FORMAT_FAILURES = ("tool_use_failed", "output_parse_failed")


def is_format_failure(error: Exception) -> bool:
    return isinstance(error, groq.BadRequestError) and any(
        code in str(error) for code in FORMAT_FAILURES
    )


def invoke_structured(runnable, messages, *, config=None):
    """invoke() with ONE retry when the reply's FORMAT failed.

    gpt-oss on Groq sometimes returns a valid answer in the wrong shape: a
    tool call named "json", or plain text instead of the tool call. Groq
    rejects it (400). Seen in slice 4 (R3: ~1 call in 10 on test), slice 6
    and slice 8. The content was usually fine and the format wasn't, so asking
    again is the right fix. Any other error, or a second failure, raises.
    Used by every structured LLM call (R1, R2, R3, R5).
    """
    try:
        return runnable.invoke(messages, config=config)
    except groq.BadRequestError as e:
        if not is_format_failure(e):
            raise
        logger.warning("format failure from the model; retrying once")
        return runnable.invoke(messages, config=config)


def get_chat_groq_model() -> ChatGroq:
    options = {}
    if settings.groq_reasoning_effort:
        # Only sent when configured: non-reasoning models may reject the parameter.
        options["reasoning_effort"] = settings.groq_reasoning_effort

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=2,
        timeout=30,
        **options,
    )


def get_judge_model() -> ChatGroq:
    """The eval judge (slice 6 module 6): a DIFFERENT model family from the
    answerer, so it doesn't share its blind spots or favour its own phrasing.
    No reasoning_effort: that setting belongs to the answerer's model."""
    return ChatGroq(
        model=settings.judge_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=2,
        timeout=60,
    )
