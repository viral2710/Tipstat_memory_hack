import os
import re

src = r"C:\Users\User\.gemini\antigravity-cli\brain\b3395e79-f01e-4a85-adf6-87eb9070cf85\.system_generated\logs\transcript.jsonl"
dst_session = r"C:\Users\User\Desktop\Tipstat_memory_hack\session_logs\antigravity_current_session.jsonl"
dst_prompt = r"C:\Users\User\Desktop\Tipstat_memory_hack\prompt_history\antigravity_session.jsonl"

os.makedirs(os.path.dirname(dst_session), exist_ok=True)
os.makedirs(os.path.dirname(dst_prompt), exist_ok=True)

if os.path.exists(src):
    with open(src, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Redact OpenRouter and standard API keys
    cleaned = re.sub(r"sk-or-v1-[a-zA-Z0-9]+", "[REDACTED_API_KEY]", content)
    cleaned = re.sub(r"sk-[a-zA-Z0-9]{20,}", "[REDACTED_API_KEY]", cleaned)

    with open(dst_session, "w", encoding="utf-8") as f:
        f.write(cleaned)
    with open(dst_prompt, "w", encoding="utf-8") as f:
        f.write(cleaned)

    matches = re.findall(r"sk-or-v1-[a-zA-Z0-9]+", cleaned)
    print(f"Exported {len(cleaned)} chars. OpenRouter keys found: {len(matches)}")
else:
    print("Source transcript not found!")
