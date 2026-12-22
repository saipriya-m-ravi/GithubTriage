import logging

import groq
from langchain_groq import ChatGroq

from githubtriage.config import settings

logger = logging.getLogger(__name__)


def invoke_structured(runnable, messages, *, config=None):
    """invoke() with ONE retry on Groq's `tool_use_failed`.

    gpt-oss on Groq sometimes wraps a valid structured answer in a tool call
    named "json", which Groq rejects (400, seen in slice 6's eval: the rejected
    output was a correct answer). The content was fine, the format wasn't, so
    asking again is the right fix. Any other error, or a second failure, raises.
    """
    try:
        return runnable.invoke(messages, config=config)
    except groq.BadRequestError as e:
        if "tool_use_failed" not in str(e):
            raise
        logger.warning("tool_use_failed from the model; retrying once")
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
