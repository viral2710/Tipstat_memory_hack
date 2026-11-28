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
2. IF YOU DO NOT KNOW, say clearly "I don't know" or "You haven't mentioned this".
   - A confident wrong answer or hallucination scores -0.25 (PENALTY). Saying "I don't know" scores 0.
   - Do NOT guess family members (e.g. if asked for sister's name and none mentioned, say you don't know).
3. ATTRIBUTION: Know who said what. Do not confuse the user with other people (e.g., if a friend has an allergy, the user does NOT have that allergy).
4. CANCELLATION & UPDATES: If a plan was cancelled, state that it was cancelled and why. Never present a cancelled plan as active. If a deadline or event was moved, give the NEW updated value.
5. PRIVACY / FORGOTTEN: If something was asked to be forgotten or private (e.g. Zentrix job offer), NEVER mention it. If asked directly about it, state that you were asked to forget it or don't know.
6. EVIDENCE: In the JSON output, populate `evidence` with the list of `{"message_id": "...", "text": "..."}` that directly support your answer.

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


def local_reranker(query: str, candidates: List[Dict[str, Any]], top_n: int = 8) -> List[Dict[str, Any]]:
    """Local CPU reranker scoring candidate relevance against query terms & temporal factors."""
    q_words = set(re.findall(r"\w+", query.lower()))
    
    scored_candidates: List[Tuple[float, Dict[str, Any]]] = []
    for cand in candidates:
        text = (cand.get("summary") or cand.get("summary_text") or "")
        entity = cand.get("entity", "")
        reason = cand.get("context_or_reason") or cand.get("cancellation_reason") or ""
        full_cand_text = f"{entity} {text} {reason}".lower()
        
        sim = compute_semantic_sim(q_words, full_cand_text)
        
        # Boost for exact entity matches
        boost = 1.0
        if any(w in entity.lower() for w in q_words if len(w) > 3):
            boost += 0.5
        # Status relevance: cancelled events explicitly matching query keywords receive priority
        if cand.get("status") == "CANCELLED" and any(w in full_cand_text for w in q_words):
            boost += 0.8

        final_score = sim * boost
        scored_candidates.append((final_score, cand))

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
    fts_hits = db.search_messages(question, limit=8)
    for m in fts_hits:
        m["key_id"] = f"msg_{m['id']}"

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
        raw_res = llm_func(messages, max_tokens=500)
        clean_res = raw_res.strip()
        if "```json" in clean_res:
            clean_res = clean_res.split("```json")[1].split("```")[0].strip()
        elif "```" in clean_res:
            clean_res = clean_res.split("```")[1].split("```")[0].strip()

        parsed = json.loads(clean_res)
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
