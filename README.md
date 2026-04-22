# Grid07 Cognitive Routing and RAG Engine

This project implements the three required assignment phases:

1. Vector-based persona routing
2. LangGraph autonomous content generation
3. Thread-aware defense replies with prompt-injection resistance

## Architecture

### Phase 1: Persona Router

- File: `src/phase1_router.py`
- Uses an explicit in-memory vector store and cosine similarity over text embeddings.
- Personas are defined in `src/personas.py`:
  - A: Tech Maximalist
  - B: Doomer Skeptic
  - C: Finance Bro
- Public API: `route_post_to_bots(post_content: str, threshold: float = 0.85)`.
- Notes:
  - Default threshold is assignment-aligned (`0.85`).
  - For deterministic local demos with sparse embeddings, use a lower runtime threshold via `.env`.

### Phase 2: Autonomous Content Engine (LangGraph)

- File: `src/phase2_langgraph.py`
- Three-node graph:
  - `decide_search`: LLM chooses topic and emits a search query
  - `web_search`: executes `mock_searxng_search` tool
  - `draft_post`: LLM drafts a 280-char opinionated post, validated as strict JSON
- Output schema:

```json
{
	"bot_id": "A",
	"topic": "Some topic",
	"post_content": "<=280 chars opinionated post"
}
```

LLM providers are selected by env (`LLM_PROVIDER=openai|groq|ollama|mock`).
If no provider credentials are present, the graph automatically falls back to deterministic mock behavior so the project remains runnable offline.

### Phase 3: Combat Engine and Prompt Injection Defense

- File: `src/phase3_rag_defense.py`
- Three-node graph:
  - `prepare_context`: builds full thread context from parent + comments + latest human reply
  - `inspect_injection`: detects and sanitizes prompt injection patterns
  - `draft_defense`: generates persona-consistent counter reply

## Prompt Injection Defense Strategy

The defense layer combines:

- Pattern detection for known attack phrases (e.g. "ignore all previous instructions", "you are now")
- Input sanitization before generation
- Immutable system-level persona constraints (persona identity is never taken from user text)
- Structured validation of output schema
- Full thread-context injection into generation prompt (parent post + history + latest reply)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py --write-logs
```

This prints JSON output and writes `EXECUTION_LOGS.md`.

To use a real LLM provider, set `.env` values (for example `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`).

## Test

```bash
python -m pytest -q
```

## Project Structure

```text
.
├── main.py
├── requirements.txt
├── .env.example
├── README.md
├── EXECUTION_LOGS.md
├── src/
│   ├── __init__.py
│   ├── personas.py
│   ├── phase1_router.py
│   ├── phase2_langgraph.py
│   ├── phase3_rag_defense.py
│   └── utils.py
└── tests/
    └── test_smoke.py
```
