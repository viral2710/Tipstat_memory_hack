"""MemorySystem implementation routing to memory_core modules."""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict

from memory_core.db import MemoryDatabase
from memory_core.ingest import process_incoming_message
from memory_core.retrieve import answer_question
from memory_core.agent import execute_agent_job

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")


def llm(messages, max_tokens: int = 500, temperature: float = 0.2) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


class MemorySystem:
    def __init__(self) -> None:
        self.db = MemoryDatabase()
        self.latest_ts = "2026-11-01T00:00:00+05:30"

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        self.db.reset()
        self.latest_ts = "2026-11-01T00:00:00+05:30"

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order."""
        if "ts" in message:
            self.latest_ts = message["ts"]
        process_incoming_message(message, self.db, llm)

    def answer(self, question: str) -> dict:
        """Answer from what you remember. 'Now' is the timestamp of the latest message."""
        return answer_question(question, self.db, self.latest_ts, llm)

    def act(self, request: str, world: dict) -> dict:
        """Carry out request using the mock world. 'Now' is the latest message's timestamp."""
        return execute_agent_job(request, world, self.db, self.latest_ts, llm)
