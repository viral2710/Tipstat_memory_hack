"""SQLite-backed storage for raw messages, FTS5 full-text search, and structured facts."""
from __future__ import annotations

import sqlite3
import json
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

DEFAULT_DB_PATH = os.environ.get("MEMORY_DB_PATH") or os.path.join(tempfile.gettempdir(), "memory_hack.sqlite3")


class MemoryDatabase:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        cur = self.conn.cursor()
        # 1. Raw Messages Store
        cur.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                ts TEXT NOT NULL,
                type TEXT NOT NULL,
                source TEXT,
                summary_text TEXT,
                raw_json TEXT NOT NULL
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_msg_ts ON messages(ts);")

        # 2. FTS5 Full Text Index for Raw Content
        cur.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                id UNINDEXED,
                content,
                tokenize='porter unicode61'
            );
        """)

        # 3. Structured Facts & Entity Store with Provenance, Status, and Lineage DAG
        cur.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity TEXT NOT NULL,
                fact_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                context_or_reason TEXT,
                location TEXT,
                out_of_town INTEGER DEFAULT 0,
                importance TEXT DEFAULT 'MEDIUM',
                date_referenced TEXT,
                speaker TEXT DEFAULT 'user',
                source_message_id TEXT NOT NULL,
                created_at_ts TEXT NOT NULL,
                status TEXT DEFAULT 'ACTIVE', -- 'ACTIVE', 'SUPERSEDED', 'CANCELLED', 'FORGOTTEN'
                cancellation_reason TEXT,
                superseded_by INTEGER,
                parent_fact_id INTEGER,
                caused_by_fact_id INTEGER,
                FOREIGN KEY(parent_fact_id) REFERENCES facts(id),
                FOREIGN KEY(caused_by_fact_id) REFERENCES facts(id)
            );
        """)
        # Auto-migrate table if older schema exists
        cols = [r[1] for r in cur.execute("PRAGMA table_info(facts)").fetchall()]
        if "location" not in cols:
            cur.execute("ALTER TABLE facts ADD COLUMN location TEXT;")
        if "out_of_town" not in cols:
            cur.execute("ALTER TABLE facts ADD COLUMN out_of_town INTEGER DEFAULT 0;")

        cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(status);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_entity ON facts(entity);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_parent ON facts(parent_fact_id);")
        self.conn.commit()

    def reset(self) -> None:
        """Clear all stored data on /reset."""
        cur = self.conn.cursor()
        cur.execute("DELETE FROM messages;")
        cur.execute("DELETE FROM messages_fts;")
        cur.execute("DELETE FROM facts;")
        self.conn.commit()

    def add_raw_message(self, msg_id: str, ts: str, msg_type: str, source: str | None, text: str, raw_data: dict) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO messages (id, ts, type, source, summary_text, raw_json) VALUES (?, ?, ?, ?, ?, ?)",
            (msg_id, ts, msg_type, source, text, json.dumps(raw_data, ensure_ascii=False))
        )
        # Populate FTS5
        cur.execute("INSERT INTO messages_fts (id, content) VALUES (?, ?)", (msg_id, text))
        self.conn.commit()

    def add_fact(
        self,
        entity: str,
        fact_type: str,
        summary: str,
        source_message_id: str,
        created_at_ts: str,
        context_or_reason: str | None = None,
        location: str | None = None,
        out_of_town: bool = False,
        importance: str = "MEDIUM",
        date_referenced: str | None = None,
        speaker: str = "user",
        status: str = "ACTIVE",
        cancellation_reason: str | None = None,
        superseded_by: int | None = None,
        parent_fact_id: int | None = None,
        caused_by_fact_id: int | None = None
    ) -> int:
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO facts (
                entity, fact_type, summary, context_or_reason, location, out_of_town, importance,
                date_referenced, speaker, source_message_id, created_at_ts, status,
                cancellation_reason, superseded_by, parent_fact_id, caused_by_fact_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            entity, fact_type, summary, context_or_reason, location, 1 if out_of_town else 0, importance,
            date_referenced, speaker, source_message_id, created_at_ts, status,
            cancellation_reason, superseded_by, parent_fact_id, caused_by_fact_id
        ))
        fact_id = cur.lastrowid
        self.conn.commit()
        return fact_id

    def trace_entity_lineage(self, entity_keyword: str, max_depth: int = 10) -> List[Dict[str, Any]]:
        """Walk the causality and history DAG for an entity using a recursive CTE."""
        cur = self.conn.cursor()
        cur.execute("""
            WITH RECURSIVE lineage AS (
                -- Anchor member: start from matching facts for the entity
                SELECT id, entity, fact_type, summary, context_or_reason, speaker,
                       source_message_id, created_at_ts, status, parent_fact_id, caused_by_fact_id,
                       0 AS level
                FROM facts
                WHERE lower(entity) LIKE ? AND status != 'FORGOTTEN'

                UNION ALL

                -- Recursive member: traverse parents and causal links
                SELECT f.id, f.entity, f.fact_type, f.summary, f.context_or_reason, f.speaker,
                       f.source_message_id, f.created_at_ts, f.status, f.parent_fact_id, f.caused_by_fact_id,
                       l.level + 1
                FROM facts f
                JOIN lineage l ON f.id = l.parent_fact_id OR f.id = l.caused_by_fact_id
                WHERE l.level < ? AND f.status != 'FORGOTTEN'
            )
            SELECT DISTINCT id, entity, fact_type, summary, context_or_reason, speaker,
                            source_message_id, created_at_ts, status, level
            FROM lineage
            ORDER BY created_at_ts ASC;
        """, (f"%{entity_keyword.lower().strip()}%", max_depth))
        return [dict(row) for row in cur.fetchall()]

    def mark_superseded(self, keywords: List[str], newer_fact_id: int | None = None) -> int:
        """Mark facts matching entity keywords as SUPERSEDED."""
        count = 0
        cur = self.conn.cursor()
        for kw in keywords:
            kw_clean = kw.strip().lower()
            if not kw_clean:
                continue
            cur.execute("""
                UPDATE facts 
                SET status = 'SUPERSEDED', superseded_by = ?
                WHERE status = 'ACTIVE' AND (
                    lower(entity) LIKE ? OR lower(summary) LIKE ?
                )
            """, (newer_fact_id, f"%{kw_clean}%", f"%{kw_clean}%"))
            count += cur.rowcount
        self.conn.commit()
        return count

    def mark_cancelled(self, keywords: List[str], reason: str | None) -> int:
        """Mark facts matching entity keywords as CANCELLED."""
        count = 0
        cur = self.conn.cursor()
        for kw in keywords:
            kw_clean = kw.strip().lower()
            if not kw_clean or len(kw_clean) < 3:
                continue
            # Match strictly on entity or exact word boundary to prevent accidental collateral cancellations
            cur.execute("""
                UPDATE facts 
                SET status = 'CANCELLED', cancellation_reason = ?
                WHERE status = 'ACTIVE' AND (
                    lower(entity) LIKE ? OR lower(summary) LIKE ?
                )
            """, (reason, f"%{kw_clean}%", f"% {kw_clean} %"))
            count += cur.rowcount
        self.conn.commit()
        return count

    def mark_forgotten(self, keywords: List[str]) -> int:
        """Mark facts matching keywords as FORGOTTEN and tombstone them."""
        count = 0
        cur = self.conn.cursor()
        for kw in keywords:
            kw_clean = kw.strip().lower()
            if not kw_clean:
                continue
            cur.execute("""
                UPDATE facts 
                SET status = 'FORGOTTEN'
                WHERE (
                    lower(entity) LIKE ? OR lower(summary) LIKE ? OR lower(context_or_reason) LIKE ?
                )
            """, (f"%{kw_clean}%", f"%{kw_clean}%", f"%{kw_clean}%"))
            count += cur.rowcount
        self.conn.commit()
        return count

    def get_active_facts(self) -> List[Dict[str, Any]]:
        """Fetch all currently active facts (excluding FORGOTTEN / SUPERSEDED / CANCELLED)."""
        cur = self.conn.cursor()
        cur.execute("""
            SELECT id, entity, fact_type, summary, context_or_reason, location, out_of_town, importance,
                   date_referenced, speaker, source_message_id, created_at_ts, status
            FROM facts
            WHERE status = 'ACTIVE'
            ORDER BY id ASC
        """)
        return [dict(row) for row in cur.fetchall()]

    def get_cancelled_facts(self) -> List[Dict[str, Any]]:
        """Fetch recently cancelled facts so the system knows what stopped being true."""
        cur = self.conn.cursor()
        cur.execute("""
            SELECT id, entity, summary, cancellation_reason, source_message_id, created_at_ts
            FROM facts
            WHERE status = 'CANCELLED'
            ORDER BY id DESC LIMIT 15
        """)
        return [dict(row) for row in cur.fetchall()]

    def search_messages(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """FTS5 full text search over raw messages with robust tokenization."""
        cur = self.conn.cursor()
        # Clean query for FTS5 (split hyphens, colons, punctuation into words)
        clean_text = query.replace("-", " ").replace(":", " ").replace('"', " ").replace("'", " ").replace("?", " ").replace("!", " ")
        words = clean_text.split()
        
        # Keep words longer than 2 chars OR recognized 2-letter uppercase acronyms like PR, DM, CI, B2, B1
        safe_words = [
            w for w in words 
            if len(w) > 2 or w.upper() in {"PR", "DM", "CI", "B1", "B2", "6E"}
        ]
        if not safe_words:
            return []

        # Join with OR across all valid query words
        fts_query = " OR ".join(safe_words[:16])
        try:
            cur.execute("""
                SELECT m.id, m.ts, m.type, m.source, m.summary_text
                FROM messages_fts f
                JOIN messages m ON f.id = m.id
                WHERE messages_fts MATCH ?
                LIMIT ?
            """, (fts_query, limit))
            return [dict(row) for row in cur.fetchall()]
        except Exception:
            return []

    def get_inbound_dms(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch direct messages sent to the user (@arjun)."""
        cur = self.conn.cursor()
        cur.execute("""
            SELECT id, ts, type, source, summary_text
            FROM messages
            WHERE summary_text LIKE '%channel=@arjun%' OR summary_text LIKE '%to=@arjun%' OR summary_text LIKE '%"to": "@arjun"%'
            ORDER BY ts DESC
            LIMIT ?
        """, (limit,))
        return [dict(row) for row in cur.fetchall()]

    def get_message_by_id(self, msg_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute("SELECT id, ts, type, source, summary_text, raw_json FROM messages WHERE id = ?", (msg_id,))
        row = cur.fetchone()
        return dict(row) if row else None
