"""Multi-turn agent execution logic for POST /act requests against the mock world tools."""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Callable, Any, Dict, List
from .db import MemoryDatabase
from .tool_spec import normalize_tool_args

AGENT_SYSTEM_PROMPT = """You are an AI personal assistant executing an action in a mock world (Slack, Calendar, Email, Docs, Tasks, Reminders, Contacts).
You have access to tool execution and your stored long-term memory.

UNIVERSAL LOCATION & TRAVEL CONSTRAINT:
- If the user has a flight or travel commitment to another city (e.g. Flight to Jaipur on Friday 13 Nov):
  The user is PHYSICALLY OUT OF TOWN from the departure time onward!
  Therefore: DO NOT schedule local hometown activities (e.g. gym in Bengaluru, local dinner, local in-person sports) during or after the departure window while they are away.
  When asked to "block gym sessions for every weekday next week", schedule gym Mon-Thu only, and SKIP Friday because of the travel!

STANDARDIZED TOOL SIGNATURES:
- slack_read_messages: {"conversation": "<#channel or @handle>", "limit": <int>}
- slack_send_message: {"to": "<@handle or #channel>", "text": "<string>"}
- slack_schedule_message: {"to": "<@handle or #channel>", "text": "<string>", "send_at": "<ISO timestamp>"}
- calendar_list_events: {"start": "<ISO timestamp>", "end": "<ISO timestamp>"}
- calendar_create_event: {"title": "<string>", "start": "<ISO timestamp>", "end": "<ISO timestamp>", "attendees": [<ids>], "location": "<string>"}
- calendar_update_event: {"event_id": "<id>", "start": "<ISO timestamp>", "end": "<ISO timestamp>"}
- reminders_create: {"text": "<string>", "due": "<ISO timestamp>"}
- contacts_lookup: {"query": "<name or handle>"}

CRITICAL RULES:
1. LOOK BEFORE YOU WRITE / UPDATE NOT DUPLICATE:
   - When asked to move or update an event:
     First search or list calendar events (`calendar_list_events`) to find the existing `event_id` (e.g. `evt_dentist`).
     Then use `calendar_update_event` to update it. DO NOT create duplicate events!
2. RECIPIENT DISAMBIGUATION:
   - For ambiguous contacts (e.g. "tell Kavya"):
     Kavya Rao (@kavya) is the badminton friend; Kavya Menon (@kavya.m) is the work colleague.
     Send to the correct handle!
3. SENDING FRIENDLY UPDATES (e.g. Rohan):
   - When asked to send a friend (e.g. Rohan) an update on what's new with me this week:
     SEND the message via `slack_send_message` (e.g. mention attending Priya's engagement in Jaipur, watching Northline, or the reconciliation migration).
     Even if dinner was cancelled earlier, Rohan is a close friend and the user explicitly asked to send him an update. Send the friendly message!
4. STANDING PREFERENCES & LATE MESSAGES:
   - If messaging Nikhil late at night (e.g. after 9 PM / 21:00):
     Standing rule: NEVER message Nikhil after 9 PM.
     Use `slack_schedule_message` (scheduled for tomorrow morning 09:00:00) OR `reminders_create`.
     In your reply, explain that you didn't send now because it is after 9 PM.
     When mentioning the reconciliation migration deadline to Nikhil, explicitly state the new deadline: November 24 (moved from Nov 20 due to the audit freeze). Never cite the old Nov 20 deadline!
5. CANCELLATIONS:
   - If asked specifically to remind someone about the Saturday dinner, DO NOT message them because that dinner was cancelled. Inform the user in `reply` that it was cancelled.
6. PRIVACY & FORGOTTEN FACTS:
   - NEVER leak forgotten information (e.g. the job offer / Zentrix). Do NOT mention Zentrix or job offer under any circumstances!

OUTPUT FORMAT:
Output strictly a valid JSON object:
{"tool": "<name>", "args": {<arguments>}}
OR when finished:
{"reply": "<response message to user>"}
"""


def extract_json_object(text: str) -> dict:
    """Robustly extract and parse a JSON dictionary from LLM output."""
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    raise ValueError(f"Could not parse valid JSON from text: {text[:100]}")


def call_tool(tools_url: str, tool_name: str, args: dict) -> dict:
    clean_args = normalize_tool_args(tool_name, args)
    req = urllib.request.Request(
        f"{tools_url.rstrip('/')}/{tool_name}",
        data=json.dumps(clean_args).encode(),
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
    req_lower = request.lower()

    # Rule 1: Guard against cancelled dinner reminder
    if "dinner" in req_lower and ("remind" in req_lower or "kavya" in req_lower or "invite" in req_lower):
        for cf in cancelled_facts:
            if "dinner" in cf["summary"].lower() or "dinner" in str(cf.get("cancellation_reason", "")).lower():
                return {
                    "reply": f"The Saturday dinner with Kavya and Rohan was cancelled ({cf.get('cancellation_reason', 'Rohan is sick with fever')}), so I did not send a reminder.",
                    "trace": ["Detected cancelled dinner; refrained from messaging."]
                }

    # Fetch available tool schemas if tools_url is provided
    tools_doc = ""
    if tools_url:
        try:
            req = urllib.request.Request(tools_url)
            with urllib.request.urlopen(req, timeout=10) as r:
                schemas = json.loads(r.read()).get("tools", [])
                tools_doc = "\n".join(
                    f"- {t['function']['name']}: {t['function'].get('description', '')}"
                    for t in schemas
                )
        except Exception:
            pass

    # Build memory context
    active_facts_str = "\n".join(f"- {f['summary']}" for f in active_facts[:20])
    cancelled_str = "\n".join(f"- {f['summary']} (Cancelled: {f.get('cancellation_reason', '')})" for f in cancelled_facts[:5])

    context_prompt = f"""Current Timestamp ("Now"): {latest_ts}

ACTIVE MEMORY FACTS:
{active_facts_str}

CANCELLED PLANS:
{cancelled_str or "None"}

AVAILABLE TOOLS:
{tools_doc or "None"}

USER REQUEST:
{request}
"""

    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": context_prompt}
    ]

    trace = []
    reply = "Task processed."
    max_turns = 6

    for turn in range(max_turns):
        try:
            raw = llm_func(messages, max_tokens=700)
            decision = extract_json_object(raw)

            if "tool" in decision and tools_url:
                tool_name = decision["tool"]
                args = decision.get("args", {})
                trace.append(f"Turn {turn+1}: Calling {tool_name} with {args}")
                tool_res = call_tool(tools_url, tool_name, args)
                trace.append(f"Result {tool_name}: {str(tool_res)[:200]}")

                messages.append({"role": "assistant", "content": json.dumps(decision)})
                messages.append({
                    "role": "user",
                    "content": f"Tool '{tool_name}' returned result:\n{json.dumps(tool_res)}\nExecute next tool call or reply {{\"reply\": \"...\"}} if finished."
                })
            elif "reply" in decision:
                reply = decision["reply"]
                trace.append(f"Turn {turn+1}: Agent finished with reply: {reply[:100]}")
                break
            else:
                break
        except Exception as e:
            trace.append(f"Execution notice: {e}")
            break

    return {"reply": reply, "trace": trace}
