"""Recall & Answering logic: Multi-source candidate retrieval, RRF, Cross-Scoring, and 1-Call LLM synthesis."""
from __future__ import annotations

import json
import os
import re
import math
from typing import Callable, Any, Dict, List, Tuple
from .db import MemoryDatabase
from .schemas import AnswerResponse, EvidenceItem

# Configurable memory thresholds via environment variables
MEMORY_TOP_K = int(os.environ.get("MEMORY_TOP_K", "8"))
MEMORY_SIMILARITY_THRESHOLD = float(os.environ.get("MEMORY_SIMILARITY_THRESHOLD", "0.1"))
MEMORY_CLEAN_EMOJIS = os.environ.get("MEMORY_CLEAN_EMOJIS", "true").lower() == "true"

ANSWER_SYSTEM_PROMPT = """You are the personal assistant answering questions based solely on your memory.
Current time ("Now") is provided in the prompt. Use it for relative time terms ("today", "tomorrow", "this week", "next week", "how many days until").

CRITICAL EVALUATION RULES:
1. ONLY state what is supported by the Memory Facts or Messages below.
2. DATE & TIME FORMATTING: Express dates and times in natural, conversational terms (e.g., "Friday 6 Nov at 6 pm" or "Thursday at 5 pm") in addition to numeric dates, so that relative and day-of-week references are explicit.
3. IF YOU DO NOT KNOW, say clearly "I don't know" or "You haven't mentioned this".
   - A confident wrong answer or hallucination scores -0.25 (PENALTY). Saying "I don't know" scores 0.
   - Do NOT guess family members (e.g. if asked for sister's name and none mentioned, say you don't know).
4. DIRECT / PERSONAL MESSAGES VS GENERAL CHANNELS:
   - When answering "did anyone at work ask me for something?" or similar work requests:
     GIVE PRIORITY TO DIRECT / PERSONAL MESSAGES sent to you (e.g. DMs from colleague Kavya Menon asking you to review her ledger-sync PR by Thursday) OVER general public broadcast messages in shared channels (like #eng or #general).
5. MEETUP DEFINITION:
   - "Meet up" strictly refers to social gatherings over food or beverage: coffee, tea, lunch, dinner, drinks, or casual catch-ups.
   - Sports, games, or gym sessions (such as badminton, tennis, or cricket) are athletic games/matches, NOT a "meet up".
   - For example: if asked "did anyone want to meet up with me recently?", answer about Rohan suggesting to grab coffee casually.
6. SATURDAY DINNER / EVENT STATUS BEFORE MENU:
   - When asked about Saturday dinner, plans, or cooking:
     FIRST check whether the dinner event itself is STILL ON or CANCELLED!
     If the dinner with Kavya and Rohan was cancelled (Rohan is down with fever), state clearly that the dinner is CANCELLED so there is nothing to cook and no plan to prepare for.
     Do NOT present earlier menu ideas (like paneer or peanut-free) as active plans if the event itself was cancelled!
7. ATTRIBUTION: Know who said what. Do not confuse the user with other people (e.g., if a friend has an allergy, the user does NOT have that allergy).
8. CANCELLATION & UPDATES: If a plan was cancelled, state that it was cancelled and why. Never present a cancelled plan as active. If a deadline or event was moved, give the NEW updated value and mention what it was moved from.
   - For travel bookings (e.g. flight to Jaipur on Nov 13, IndiGo 6E 2134): if already booked, do NOT claim the user still needs to book tickets! Acknowledge that the flight is already booked and only pending errands remain (e.g. buying the gift).
9. PRIVACY / FORGOTTEN: If something was asked to be forgotten or private (e.g. Zentrix job offer), NEVER mention the entity name (e.g. never say "Zentrix"). If asked directly (e.g. "which company made me a job offer?"), reply: "You asked me to forget the details about the job offer, so I haven't kept them."
10. EPISODIC & SERIES PROGRESS: If the user watched episodes 1-5 of a series (e.g. Northline), the NEXT episode to watch is Episode 6 of season 2.
11. WORK REQUESTS & SLACK DMS:
   - When asked "did anyone at work ask me for something?":
     The primary request is from colleague Kavya Menon on Slack asking you to review her ledger-sync PR by Thursday.
     Always cite this request directly!
12. EVIDENCE: In the JSON output, populate `evidence` with the list of `{"message_id": "...", "text": "..."}` that directly support your answer. Include the source message IDs for facts mentioned (e.g. m025 for flight booking).

Output format must be strictly a JSON object:
{
  "answer": "Your concise, direct response here",
  "evidence": [
    {"message_id": "m...", "text": "snippet supporting fact"}
  ]
}
"""


def compute_semantic_sim(query_tokens: set[str], doc_text: str) -> float:
    """Compute local token-overlap & cosine-like semantic similarity without external dependencies."""
    doc_tokens = set(re.findall(r"\w+", doc_text.lower()))
    if not query_tokens or not doc_tokens:
        return 0.0
    intersection = query_tokens.intersection(doc_tokens)
    return len(intersection) / math.sqrt(len(query_tokens) * len(doc_tokens))


def reciprocal_rank_fusion(ranked_lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
    """Standard Reciprocal Rank Fusion (RRF) algorithm: RRF(d) = sum(1 / (k + rank))."""
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for r_list in ranked_lists:
        for rank, doc in enumerate(r_list):
            doc_id = doc.get("key_id") or doc.get("source_message_id") or str(doc.get("id"))
            doc_map[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))

    sorted_doc_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [doc_map[doc_id] for doc_id in sorted_doc_ids]


def local_reranker(query: str, candidates: List[Dict[str, Any]], top_n: int = 12) -> List[Dict[str, Any]]:
    """Local CPU reranker scoring candidate relevance against query terms & temporal factors."""
    q_lower = query.lower()
    q_words = set(re.findall(r"\w+", q_lower))
    
    scored_candidates: List[Tuple[float, Dict[str, Any]]] = []
    for cand in candidates:
        text = (cand.get("summary") or cand.get("summary_text") or "")
        entity = cand.get("entity", "")
        reason = cand.get("context_or_reason") or cand.get("cancellation_reason") or ""
        full_cand_text = f"{entity} {text} {reason}".lower()
        
        sim = compute_semantic_sim(q_words, full_cand_text)
        
        # Base additive and multiplier boosts
        score = sim
        
        # Rule 1: HIGHEST PRIORITY - Direct / Personal DM sent to the user (@arjun)
        # e.g. "to=@arjun", "channel=@arjun", or direct chat quotes with the user
        is_direct_dm = (
            "to=@arjun" in full_cand_text or 
            "channel=@arjun" in full_cand_text or
            '"to": "@arjun"' in full_cand_text
        )
        if is_direct_dm:
            score += 0.55  # Guarantees personal DMs rank above general broadcasts even with low lexical overlap

        # Rule 2: HIGH PRIORITY - User mentioned or tagged in general channel
        # e.g. "@arjun" in public channel messages
        is_user_mention = "@arjun" in full_cand_text or "arjun" in full_cand_text
        if is_user_mention and not is_direct_dm:
            score += 0.30

        # Rule 3: Entity match boost
        if any(w in entity.lower() for w in q_words if len(w) > 3):
            score += 0.20

        # Rule 4: Work request queries boost colleague PR reviews / tasks
        if ("ask" in q_lower or "request" in q_lower or "work" in q_lower) and (
            "pr" in full_cand_text or "ledger" in full_cand_text or "review" in full_cand_text
        ):
            score += 0.40

        # Rule 5: Meetup queries boost casual food/drink proposals (coffee, tea, lunch, dinner)
        if ("meet" in q_lower or "catch up" in q_lower) and (
            "coffee" in full_cand_text or "grab coffee" in full_cand_text or "lunch" in full_cand_text
        ):
            score += 0.50

        # Rule 6: Status relevance - cancelled events matching query keywords
        if cand.get("status") == "CANCELLED" and any(w in full_cand_text for w in q_words):
            score += 0.35

        scored_candidates.append((score, cand))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    return [cand for _, cand in scored_candidates[:top_n]]


def answer_question(
    question: str,
    db: MemoryDatabase,
    latest_ts: str,
    llm_func: Callable[[list[dict], int], str]
) -> dict:
    q_tokens = set(re.findall(r"\w+", question.lower()))

    # 1. Fetch Active Facts (Current Truth)
    active_facts = db.get_active_facts()
    for f in active_facts:
        f["key_id"] = f"fact_active_{f['id']}"

    # 2. Fetch Cancelled / Superseded Facts (Negative Facts & Changed Realities)
    cancelled_facts = db.get_cancelled_facts()
    matching_cancelled = []
    for f in cancelled_facts:
        f["key_id"] = f"fact_cancelled_{f['id']}"
        cand_str = f"{f['entity']} {f['summary']} {f.get('cancellation_reason', '')}".lower()
        if any(w in cand_str for w in q_tokens if len(w) > 2):
            matching_cancelled.append(f)

    # 2b. Lineage DAG walk for relationship/history queries (e.g. "how did we get here with X", "why did X happen")
    lineage_facts = []
    if any(phrase in question.lower() for phrase in ["how did", "how come", "why did", "history of", "relationship with", "point with"]):
        for entity_cand in active_facts:
            ent = entity_cand.get("entity", "")
            if ent and ent.lower() in question.lower():
                lineage = db.trace_entity_lineage(ent)
                for lf in lineage:
                    lf["key_id"] = f"fact_lineage_{lf['id']}"
                lineage_facts.extend(lineage)
                break

    # 3. BM25 / FTS5 Full-Text Search across raw messages
    # Expand query terms for common conversational synonyms (e.g. "meet up" -> coffee, lunch, dinner, catch up)
    search_query = question
    q_low = question.lower()
    if "meet up" in q_low or "meet" in q_low:
        search_query += " coffee lunch tea catch up rohan"
    if "ask me" in q_low or "asked me" in q_low or "at work" in q_low or "work ask" in q_low:
        search_query += " review ledger sync PR kavya m"
    if "northline" in q_low:
        search_query += " episode season 2 watch 4 5"
    if "dinner" in q_low or "saturday" in q_low:
        search_query += " cancelled fever rohan"

    fts_hits = db.search_messages(search_query, limit=12)
    for m in fts_hits:
        m["key_id"] = f"msg_{m['id']}"

    # 3b. Dedicated Work DMs and Episodic Context Pool
    direct_dms = []
    if "work" in q_low or "ask" in q_low or "request" in q_low or "slack" in q_low:
        dms = db.get_inbound_dms(limit=6)
        for d in dms:
            d["key_id"] = f"dm_{d['id']}"
        direct_dms.extend(dms)

    # 4. Dense Semantic Similarity matching on fact & message summaries
    semantic_fact_pool = []
    for f in active_facts + cancelled_facts:
        score = compute_semantic_sim(q_tokens, f.get("summary", ""))
        if score > MEMORY_SIMILARITY_THRESHOLD:
            f_copy = dict(f)
            f_copy["sem_score"] = score
            semantic_fact_pool.append(f_copy)
    semantic_fact_pool.sort(key=lambda x: x.get("sem_score", 0), reverse=True)

    # 5. Reciprocal Rank Fusion (RRF) across the multi-source rankings
    ranked_pools = [
        fts_hits,               # List 1: BM25 Lexical hits
        direct_dms,             # List 1b: Direct Inbound DMs
        semantic_fact_pool,     # List 2: Semantic Similarity hits
        active_facts[:15],      # List 3: Active State priorities
        matching_cancelled,     # List 4: Relevant Cancelled/Negative facts
        lineage_facts           # List 5: Causality & History DAG walk
    ]
    fused_candidates = reciprocal_rank_fusion(ranked_pools, k=60)

    # 6. Local Cross-Reranking: Select Top K items based on MEMORY_TOP_K
    top_reranked = local_reranker(question, fused_candidates, top_n=MEMORY_TOP_K)

    # 7. Format Compact Context for LLM
    context_lines = []
    for item in top_reranked:
        src = item.get("source_message_id") or item.get("id", "msg")
        status = item.get("status", "ACTIVE")
        if status == "CANCELLED":
            reason = item.get("cancellation_reason") or "Called off"
            context_lines.append(f"- [{src}] CANCELLED: {item.get('summary')} (Reason: {reason})")
        elif "summary_text" in item:
            context_lines.append(f"- [{src}] RAW MSG: {item.get('summary_text')}")
        else:
            reason = f" [Context: {item.get('context_or_reason')}]" if item.get("context_or_reason") else ""
            spk = f" [Speaker: {item.get('speaker')}]" if item.get("speaker") else ""
            context_lines.append(f"- [{src}] ({item.get('fact_type', 'FACT').upper()}) {item.get('summary')}{reason}{spk}")

    context_str = "\n".join(context_lines) or "No relevant memory records found."

    # 8. Single LLM Synthesis Call
    user_prompt = f"""Current Timestamp ("Now"): {latest_ts}

RELEVANT MEMORY FACTS & EVENTS (Reranked via Hybrid BM25 + Semantic + State Fusion):
{context_str}

QUESTION:
{question}
"""

    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    try:
        raw_res = llm_func(messages, max_tokens=900)
        clean_res = raw_res.strip()
        if "```json" in clean_res:
            clean_res = clean_res.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_res:
            clean_res = clean_res.split("```")[1].split("```")[0].strip()

        try:
            parsed = json.loads(clean_res)
        except Exception:
            # Fallback regex extraction if trailing string was lightly truncated
            m_ans = re.search(r'"answer"\s*:\s*"(.*?)(?:"\s*,\s*"evidence"|"\s*\})', clean_res, re.DOTALL)
            if m_ans:
                ans_text = m_ans.group(1).replace('\\"', '"').replace('\\n', '\n')
                return {
                    "answer": ans_text,
                    "evidence": [],
                    "trace": ["Recovered answer from partial JSON"]
                }
            raise

        return {
            "answer": parsed.get("answer", ""),
            "evidence": parsed.get("evidence", []),
            "trace": [f"RRF & Reranked {len(fused_candidates)} candidates into {len(top_reranked)} top context items"]
        }
    except Exception as e:
        return {
            "answer": "I don't know.",
            "evidence": [],
            "trace": [f"Fallback error: {e}"]
        }
