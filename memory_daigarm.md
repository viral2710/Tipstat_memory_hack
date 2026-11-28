# Memory Architecture & Design Diagram

This document presents the architectural block diagrams, component interactions, and data flows of the **Personal Assistant Long-Term Memory System** as specified in `MEMORY.md`.

---

## 1. High-Level Architecture Block Diagram (with RRF & Reranker)

```mermaid
flowchart TD
    subgraph INGESTION["1. Ingestion Pipeline (POST /message)"]
        RawMsg["Incoming Message / Event<br/>(Chat, Slack, Calendar, Task)"] --> FastPath{"Message Type?"}
        
        FastPath -->|"Structured Event<br/>(update_event, cancel_event)"| PyRule["Deterministic Parser<br/>(0 LLM Calls)"]
        FastPath -->|"Chat / Contentful"| LLMExtract["LLM Fact Extractor<br/>(Max 1 Call, &lt;600 tokens)"]
        
        PyRule --> StoreActions
        LLMExtract --> StoreActions["Extract: Facts, Updates, Cancellations, Forgotten"]
    end

    subgraph STORAGE["2. Hybrid Storage & Provenance Layer (SQLite + Local Vector)"]
        StoreActions --> RawTable[("Raw Message Log & FTS5<br/>• id, ts, type, source<br/>• summary, flat_text<br/>• SQLite FTS5 (BM25 Index)")]
        StoreActions --> FactTable[("Structured Facts Table<br/>• id, entity, fact_type<br/>• summary, context_or_reason<br/>• status: ACTIVE / SUPERSEDED / CANCELLED / FORGOTTEN<br/>• cancellation_reason, superseded_by<br/>• source_message_id, created_at_ts")]
        StoreActions --> VecIndex[("Local Dense Vector Index<br/>• Embeddings via fastembed (CPU)<br/>• Local MiniLM-L6-v2<br/>• 0 LLM Calls / 0 Network")]
        
        RawTable -.->|"source_message_id link"| FactTable
        FactTable -.->|"summary embeddings"| VecIndex
    end

    subgraph RECALL["3. Recall Pipeline with RRF & Reranking (POST /answer)"]
        Question["User Question<br/>+ 'Now' (latest_ts)"] --> MultiFetch["Multi-Source Candidate Retrieval"]
        
        MultiFetch -->|"1. Lexical BM25 Hits"| RawTable
        MultiFetch -->|"2. Semantic Dense Hits"| VecIndex
        MultiFetch -->|"3. ACTIVE Facts"| FactTable
        MultiFetch -->|"4. CANCELLED / SUPERSEDED Matches"| FactTable
        
        MultiFetch --> RRF["Reciprocal Rank Fusion (RRF)<br/>• Score: 1 / (60 + rank)<br/>• Merges Lexical + Semantic + Facts"]
        RRF --> Reranker["Local Reranker (CPU Cross-Encoder)<br/>• ms-marco-MiniLM-L-6-v2<br/>• Selects Top 5-8 Relevant Facts<br/>• 0 LLM Calls"]
        
        Reranker --> AssembleContext["Context Assembly (&lt;1,200 tokens)<br/>• Current active state<br/>• Explicit cancelled/updated notices<br/>• Grounding message IDs"]
        
        AssembleContext --> AnswerLLM["LLM Answer Synthesis<br/>(Strictly 1 Call, &lt;500 max_tokens)"]
        AnswerLLM -->|"Confidence Check"| Decision{"Grounding Support?"}
        Decision -->|"Supported"| AnswerOutput["Return Answer + Evidence<br/>[{'message_id': ..., 'text': ...}]"]
        Decision -->|"Unsupported / Ambiguous"| AbstainOutput["Return 'I don't know'<br/>(Prevents -0.25 penalty)"]
    end

    subgraph ACT["4. Action Pipeline (POST /act)"]
        ActRequest["Action Request"] --> ContextAssembly["Inject Active Memories<br/>& Constraints (Flights, DMs, Preferences)"]
        ContextAssembly --> ToolLoop["Agent Tool Loop (Mock World)<br/>• Slack, Calendar, Email, Docs, Tasks<br/>• Up to 12 Calls / 60k Tokens"]
    end

    subgraph BUDGET_GUARD["5. Proxy & Budget Enforcer"]
        direction LR
        B1["/message: Max 2 calls | 10k tokens<br/>(Our design: 0-1 calls)"]
        B2["/answer: Max 2 calls | 4k tokens<br/>(Our design: 1 call, ~1.2k tokens)"]
        B3["/act: Max 12 calls | 60k tokens"]
    end

    style INGESTION fill:#e8f4f8,stroke:#2b7bb9,stroke-width:2px
    style STORAGE fill:#f9f5ea,stroke:#d99b26,stroke-width:2px
    style RECALL fill:#edf7ed,stroke:#2e7d32,stroke-width:2px
    style ACT fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style BUDGET_GUARD fill:#fff3e0,stroke:#e65100,stroke-width:1px
```

---

## 2. Recall Pipeline Detail: Multi-Source Retrieval, RRF & Reranking

```mermaid
flowchart LR
    Q["User Query"] --> BM25["BM25 FTS5 Search<br/>(Exact codes, names)"]
    Q --> Dense["Dense Semantic Search<br/>(FastEmbed Cosine Sim)"]
    Q --> ActiveFilter["Active Facts Store<br/>(Current reality)"]
    Q --> CancelMatch["Cancelled Facts Match<br/>(What is no longer true)"]

    BM25 --> RRF["Reciprocal Rank Fusion<br/>RRF(d) = sum(1 / (k + r))"]
    Dense --> RRF
    ActiveFilter --> RRF
    CancelMatch --> RRF

    RRF --> CrossEncoder["Local Reranker<br/>(Cross-Encoder / MiniLM)"]
    CrossEncoder --> TopK["Top 5-8 Grounded Facts<br/>(~800-1,200 tokens)"]
    TopK --> LLM["Single LLM Answering Call<br/>(Returns Answer + Evidence)"]

    style RRF fill:#ffe0b2,stroke:#f57c00,stroke-width:2px
    style CrossEncoder fill:#c8e6c9,stroke:#388e3c,stroke-width:2px
    style LLM fill:#bbdefb,stroke:#1976d2,stroke-width:2px
```

---

## 3. Why We Need Explicit ACTIVE and CANCELLED States

```mermaid
stateDiagram-v2
    [*] --> ACTIVE: Created from chat or event

    ACTIVE --> SUPERSEDED: Updated (e.g., flight/meeting rescheduled)
    ACTIVE --> CANCELLED: Event called off (illness, conflict)
    ACTIVE --> FORGOTTEN: User issued privacy 'forget' instruction

    note right of ACTIVE
      Injected into standard prompt context.
      Represents current reality.
    end note

    note right of CANCELLED
      MUST NOT be deleted.
      Stores cancellation reason and source ID.
      Prevents -0.25 penalty by answering:
      'Was cancelled because...' instead of hallucinating.
      Prevents agent from booking conflicts.
    end note

    note right of SUPERSEDED
      Points to new fact (superseded_by).
      Allows answering temporal 'what was original' queries.
    end note

    note right of FORGOTTEN
      Completely tombstoned and scrubbed from all indexes.
      Never mentioned in answers or actions.
    end note
```

---

## 4. Architectural Summary Table

| Component | Technology | Primary Function | LLM Call Budget Used |
|---|---|---|---|
| **Raw Message Log** | SQLite FTS5 | Verbatim message history, BM25 exact phrase lookup | 0 calls |
| **Fact Store** | SQLite Relational | Structured entity memory with `ACTIVE` / `CANCELLED` states | 0 calls |
| **Semantic Index** | Local `fastembed` (CPU) | Semantic concept matching on summaries | 0 calls |
| **RRF Fusion** | Pure Python | Merges BM25, Vector, Active & Cancelled candidate pools | 0 calls |
| **Local Reranker** | Local CPU Cross-Encoder | Re-scores and selects Top 5–8 facts to fit <1,200 tokens | 0 calls |
| **Ingestion Engine** | Python + LLM Fast-path | Deterministic parsing + LLM extraction | 0 to 1 call per message |
| **Recall Engine** | Hybrid Pipeline + Single LLM | Time-aware context assembly & grounded synthesis | Exactly 1 call per answer |
| **Agent Exec** | MCP / HTTP Tool loop | Multi-tool orchestration respecting memory constraints | Up to 12 calls per act |
