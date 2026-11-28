"""Tool argument standardization, parameter aliases, and universal schema definitions."""
from __future__ import annotations
from typing import Dict, Any

# Map of common parameter aliases to exact mock world parameter names
PARAM_ALIASES: Dict[str, Dict[str, str]] = {
    "slack_read_messages": {
        "channel": "conversation",
        "to": "conversation",
        "chat": "conversation",
        "recipient": "conversation"
    },
    "slack_send_message": {
        "channel": "to",
        "recipient": "to",
        "user": "to"
    },
    "slack_schedule_message": {
        "channel": "to",
        "recipient": "to",
        "post_at": "send_at",
        "time": "send_at",
        "schedule_time": "send_at"
    },
    "contacts_lookup": {
        "name": "query",
        "search": "query",
        "handle": "query",
        "user": "query"
    },
    "calendar_create_event": {
        "name": "title",
        "summary": "title",
        "notes": "description"
    },
    "calendar_update_event": {
        "id": "event_id",
        "name": "title",
        "summary": "title",
        "notes": "description"
    },
    "reminders_create": {
        "reminder": "text",
        "title": "text",
        "content": "text",
        "due_date": "due",
        "time": "due",
        "date": "due"
    }
}


def normalize_tool_args(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Universal normalizer converting common LLM hallucinated keys into exact schema keys."""
    normalized = dict(args)
    aliases = PARAM_ALIASES.get(tool_name, {})
    for alias_key, target_key in aliases.items():
        if alias_key in normalized and target_key not in normalized:
            normalized[target_key] = normalized.pop(alias_key)
    return normalized
