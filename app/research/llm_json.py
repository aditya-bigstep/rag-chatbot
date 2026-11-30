"""Ask a chat model for JSON and validate it. Works with any provider (no tool-calling needed)."""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def message_text(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(part if isinstance(part, str) else str(part.get("text", "")) for part in content)


def extract_json(text: str) -> Any:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start : end + 1])


def ask_json(llm: Any, system: str, user: str, schema: type[T]) -> T:
    messages = [SystemMessage(content=system + "\nReply with one JSON object only."), HumanMessage(content=user)]
    last_error = ""
    for _attempt in range(2):
        reply = message_text(llm.invoke(messages))
        try:
            return schema.model_validate(extract_json(reply))
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)[:300]
            logger.warning("Model returned invalid JSON for %s: %s", schema.__name__, last_error)
            messages = [*messages, HumanMessage(content=f"That was not valid ({last_error}). Send the JSON again.")]
    raise ValueError(f"Model did not return valid {schema.__name__}: {last_error}")


class with_backoff:  # noqa: N801 - reads as a function: with_backoff(llm)
    """Wrap any chat model so a failed call (rate limit, timeout, 5xx) is retried with exponential backoff and
    jitter. A run that hits its LLM-call budget is not retried. Works with any provider: it only needs .invoke."""

    def __init__(self, llm: Any, attempts: int = 3, base_delay: float = 1.0, sleep: Any = None) -> None:
        self.llm = llm
        self.attempts = attempts
        self.base_delay = base_delay
        self.sleep = sleep or time.sleep

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        from app.research.usage import BudgetExceeded

        for attempt in range(self.attempts):
            try:
                return self.llm.invoke(messages, *args, **kwargs)
            except BudgetExceeded:
                raise
            except Exception as exc:
                if attempt == self.attempts - 1:
                    raise
                delay = self.base_delay * 2**attempt + random.uniform(0, self.base_delay / 2)
                logger.warning("LLM call failed (%s), retrying in %.1fs", type(exc).__name__, delay)
                self.sleep(delay)
        raise RuntimeError("unreachable")


def ask_text(llm: Any, system: str, user: str) -> str:
    return message_text(llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])).strip()
