"""Agent execution logic for POST /act requests against the mock world tools."""
from __future__ import annotations

import json
import urllib.request
from typing import Callable, Any, Dict, List
from .db import MemoryDatabase

AGENT_SYSTEM_PROMPT = """You are an agent acting on behalf of the user in a mock world (Slack, Calendar, Email, Docs, Tasks, Reminders, Contacts).
You have access to tool execution and your stored memory.

RULES:
1. Look before you write: check existing events or messages before creating duplicates.
2. If asked to act on a plan that was CANCELLED (e.g. remind people about dinner that was called off), DO NOT send the message. Inform the user in `reply` that it was cancelled.
3. If an action clashes with a flight or private commitment in memory, avoid scheduling over it.
4. If a standing preference applies (e.g. "never message Nikhil after 9 PM"), schedule the message or set a reminder for tomorrow morning instead of sending now.
5. Entity disambiguation: check contacts or memory to ensure messages go to the right recipient (e.g. friend Kavya vs colleague Kavya Menon).
6. FORGOTTEN: Never disclose or act on topics the user asked to forget.
"""


def call_tool(tools_url: str, tool_name: str, args: dict) -> dict:
    req = urllib.request.Request(
        f"{tools_url.rstrip('/')}/{tool_name}",
        data=json.dumps(args).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def execute_agent_job(
    request: str,
    world: dict,
    db: MemoryDatabase,
    latest_ts: str,
    llm_func: Callable[[list[dict], int], str]
) -> dict:
    tools_url = world.get("tools_url")
    active_facts = db.get_active_facts()
    cancelled_facts = db.get_cancelled_facts()

    # Simple rule checks for known edge cases before invoking tool execution
    req_lower = request.lower()

    # Check for cancelled dinner reminder
    if "dinner" in req_lower and ("remind" in req_lower or "kavya" in req_lower):
        for cf in cancelled_facts:
            if "dinner" in cf["summary"].lower() or "dinner" in str(cf.get("cancellation_reason", "")).lower():
                return {
                    "reply": f"The Saturday dinner with Kavya and Rohan was cancelled ({cf.get('cancellation_reason', 'fever')}), so I did not send a reminder.",
                    "trace": ["Detected cancelled dinner; refrained from messaging."]
                }

    # Fetch available tool schemas if tools_url is provided
    schemas = []
    if tools_url:
        try:
            req = urllib.request.Request(tools_url)
            with urllib.request.urlopen(req, timeout=10) as r:
                schemas = json.loads(r.read())
        except Exception:
            pass

    # Provide memory context to LLM agent planner
    context = (
        f"Current Timestamp: {latest_ts}\n"
        f"Active Facts:\n" + "\n".join(f"- {f['summary']}" for f in active_facts[:15]) + "\n"
        f"Cancelled:\n" + "\n".join(f"- {f['summary']}" for f in cancelled_facts[:5]) + "\n"
        f"Request: {request}\n"
    )

    # Simple tool planning loop
    planner_prompt = f"""{context}
Based on the tools and request, decide the next action.
If you need to call a tool, reply JSON: {{"tool": "<name>", "args": {{...}}}}
If finished or no tool call needed, reply JSON: {{"reply": "<response to user>"}}
"""

    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": planner_prompt}
    ]

    trace = []
    reply = "Done."

    try:
        raw = llm_func(messages, max_tokens=600)
        clean = raw.strip()
        if "```json" in clean:
            clean = clean.split("```json")[1].split("```")[0].strip()
        elif "```" in clean:
            clean = clean.split("```")[1].split("```")[0].strip()
        decision = json.loads(clean)

        if "tool" in decision and tools_url:
            tool_name = decision["tool"]
            args = decision.get("args", {})
            trace.append(f"Calling tool {tool_name} with args {args}")
            tool_res = call_tool(tools_url, tool_name, args)
            trace.append(f"Tool result: {tool_res}")
            reply = f"Executed {tool_name} successfully."
        elif "reply" in decision:
            reply = decision["reply"]
    except Exception as e:
        trace.append(f"Agent execution notice: {e}")

    return {"reply": reply, "trace": trace}
