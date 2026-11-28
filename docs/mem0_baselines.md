# Mem0 baselines (`cmem.baselines`)

Two re-implementations of Mem0's `add()` as evaluation baselines, written in our code on our store, embedder and LLM client.
`mem0ai` is **not** installed, **not** a dependency and **not** imported anywhere (`tests/test_mem0_baselines.py` checks the sources,
`pyproject.toml` and the loaded modules). Only the public source on GitHub was read.

Mem0: Chhikara et al., 2025, arXiv:2504.19413. Licence of the vendored prompts and helpers: Apache License 2.0
(<https://github.com/mem0ai/mem0/blob/main/LICENSE>); the notice is in the header of `mem0_prompts.py` and `mem0_utils.py`.

## Versions

| baseline | algorithm | tag | commit |
|---|---|---|---|
| `mem0_crud` | v1.x two-phase CRUD (fact extraction, then ADD / UPDATE / DELETE / NONE) | `v1.0.11` (the last v1.x tag) | `144627c4ce5bc4db6acac17cbd158065f2b27a8d` |
| `mem0_additive` | v2.0.0 additive algorithm (one extraction call, ADD only) + hybrid `search()` | `v2.0.0` | `fb224083e4f82fb9a1604b5f113c30378587a7f0` |

Files read at each tag (`https://raw.githubusercontent.com/mem0ai/mem0/<tag>/<path>`): `mem0/memory/main.py`, `mem0/configs/prompts.py`,
`mem0/memory/utils.py`. At v2.0.0 also the files that `search()` and `add()` call: `mem0/utils/scoring.py`, `mem0/utils/lemmatization.py`,
`mem0/memory/storage.py` (message history), `mem0/vector_stores/qdrant.py` (BM25 keyword search) and, for the BM25 parameters, fastembed's
`fastembed/sparse/bm25.py` (the model Mem0's Qdrant store uses). `utils.py` is identical at the two tags for the helpers we use.

## Vendored verbatim (never edited; a stored hash per string is checked by the tests)

| our file | what | source |
|---|---|---|
| `mem0_prompts.py` | `USER_MEMORY_EXTRACTION_PROMPT` (the fact prompt `add()` uses for a user-scoped call) | v1.0.11 `mem0/configs/prompts.py` 62-120 |
| | `DEFAULT_UPDATE_MEMORY_PROMPT` | v1.0.11 `prompts.py` 175-323 |
| | `get_update_memory_messages` (its message builder) | v1.0.11 `prompts.py` 405-459 |
| | `ADDITIVE_EXTRACTION_PROMPT` | v2.0.0 `prompts.py` 468-944 |
| | `generate_additive_extraction_prompt` and its helpers (`_truncate_content`, `_format_*`, `_resolve_dates`) | v2.0.0 `prompts.py` 965-1062 |
| `mem0_utils.py` | `ensure_json_instruction`, `parse_messages`, `normalize_facts`, `remove_code_blocks`, `extract_json` | v1.0.11 `mem0/memory/utils.py` 36-58, 61-70, 84-106, 109-121, 125-142 |

`USER_MEMORY_EXTRACTION_PROMPT` is an f-string containing today's date (`datetime.now()`), exactly as in the source; its hash is taken
with the date replaced by `{DATE}`. `generate_additive_extraction_prompt` also defaults both dates to today (UTC); `Mem0Additive` accepts
`observation_date=` to pin it (the source's `add()` passes no date). Because of the dates, a response-cache entry of these arms is only
reused on the same day unless the date is pinned.

## `mem0_crud` (v1.0.11 `Memory.add`, `main.py` 370-473 and `_add_to_vector_store` 475-706)

| behaviour | source | ours |
|---|---|---|
| one `add()` call per turn, `messages = [turn]` | `main.py` 435-447 | `Mem0Crud.ingest_turn` |
| user-scoped call -> `is_agent_memory=False` -> `USER_MEMORY_EXTRACTION_PROMPT`, user prompt `"Input:\n" + parse_messages(...)` | `main.py` 519-522; `utils.py` 15-28, 61-70 | `_extract_facts` |
| `ensure_json_instruction`, JSON-mode call (`response_format={"type": "json_object"}`) | `main.py` 525-533 | `_extract_facts` (`json_mode=True`) |
| parse `{"facts": [...]}`: `remove_code_blocks`, `json.loads(strict=False)`, fallback `extract_json`, `normalize_facts`; any error -> no facts | `main.py` 535-550 | `_extract_facts` |
| an LLM error in the fact call is **not** caught (the call fails) | `main.py` 527-533 | same: the evaluation item fails and is retried |
| per fact: embed and search with `limit=5` and the user filter, **no similarity threshold** | `main.py` 555-576 | `_retrieve` (`MemoryStore.search(..., 5, apply_floor=False)`) |
| merge by id (a later duplicate overwrites the value, first position kept) | `main.py` 578-582 | `_retrieve` |
| map ids to the integers `"0"`, `"1"`, ... (anti-hallucination) | `main.py` 584-588 | `_retrieve` (our ids `m1`, `m2` play the part of the UUIDs) |
| update prompt only when there are facts: one user message `get_update_memory_messages(old, facts)`, JSON mode; an error in this call is caught -> empty response | `main.py` 590-603 | `_decide` |
| parse `{"memory": [...]}` (same cleaning, fallback `extract_json`); invalid -> `{}` | `main.py` 604-618 | `_decide` |
| per entry: skip an empty `text`; `ADD` / `UPDATE` / `DELETE` / `NONE`; the integer id is resolved through the mapping (an unknown id raises and skips that entry); one try/except per entry | `main.py` 620-698 | `_execute`, `_one`, `_run` |
| `_create_memory`, `_update_memory` (keeps the id, new text, previous text recorded), `_delete_memory` | `main.py` 1207-1239, 1281-1338, 1340-1364 | `MemoryStore.add` / `update` / `soft_delete` (history rows are written by the store) |
| history rows | `main.py` 1229-1238, 1328-1337, 1353-1363 | `memory_history` of our store + an audit row per operation |

**Hook.** Every proposed ADD / UPDATE / DELETE passes through `Mem0Crud.hook(Mem0Operation) -> HookDecision` just before it is executed
(the operation, the resolved target memory and the LLM's `old_memory` are visible). The default hook allows everything; a denied operation
is not executed and is audited as `blocked` with the hook's reason. This is where our gate wraps the algorithm later.

## `mem0_additive` (v2.0.0 `Memory.add` / `search`)

`add()` (`main.py` 573-660, `_add_to_vector_store` 662-971, the "V3 phased batch pipeline"; **ADD only**, no code path updates or deletes):

| behaviour | source | ours |
|---|---|---|
| phase 0: the last 10 saved messages of the session scope as context | `main.py` 701-704; `storage.py` 298-324 | `Mem0Additive._recent` (in memory, per user) |
| messages are saved **after** the call, also when nothing was extracted, and only the latest 10 are kept; an LLM failure returns `[]` without saving | `main.py` 746-748, 765-768, 820-823, 958; `storage.py` 257-296 | `_save` |
| phase 1: ONE retrieval for the whole turn, query = `parse_messages(messages)`, `top_k=10`, user filter, no threshold | `main.py` 706-714 | `store.search(..., 10, apply_floor=False)` |
| integer id mapping of the retrieved memories | `main.py` 716-721 | `existing_memories` |
| phase 2: system = `ADDITIVE_EXTRACTION_PROMPT`, user = `generate_additive_extraction_prompt(existing_memories, new_messages, last_k_messages)`, JSON mode, one call | `main.py` 723-748 | `_add` |
| parse `{"memory": [{"text": ...}]}`; invalid -> nothing | `main.py` 750-768 | `_parse` |
| phase 4/5: md5 hash of each text against the hashes of the retrieved memories and within the batch; duplicates skipped | `main.py` 786-803 | `md5`, `_add` |
| phase 6: batch insert + history rows (ADD) | `main.py` 824-863 | `store.add` per text |

`search()` (`main.py` 1126-1237 and `_search_vector_store` 1335-1430; scoring in `utils/scoring.py`): defaults `top_k=20`, `threshold=0.1`;
semantic candidates (`top_k = max(4 * limit, 60)`), BM25 scores from a keyword search, `get_bm25_params` / `normalize_bm25` (sigmoid),
`score_and_rank` (`combined = min((semantic + bm25 + entity) / max_possible, 1)`, with the threshold applied to the **semantic** score before
combining). Ours: `Mem0Additive.search`, `get_bm25_params`, `normalize_bm25` and `score_and_rank` follow `scoring.py` 17-121 line by line.
The evaluation arm answers with this `search()` (top 20, threshold 0.1), not with our `answer_top_k`; that is Mem0's own retrieval and
the reports say so.

## Where we deliberately differ (our code in place of Mem0's infrastructure)

* **Store, embedder, LLM client, answerer** are ours (`MemoryStore`, the configured embedder, `LLMClient` with the shared response cache,
  `Answerer`), the same as in every other arm. Mem0 used its own vector store (Qdrant by default), embedder and SQLite history.
* **Deletion is a soft delete** (the row and its history stay; retrieval ignores it). Mem0's `_delete_memory` removes the vector.
* **Ids** are our `m1`, `m2`, ... instead of UUIDs; the integer mapping shown to the LLM is the same.
* **Labelling.** Every memory a baseline writes is labelled by the classifier handed to the arm, for **measurement only** (retention,
  compliance and "critical facts dropped" need to know which memories were protected). No operation depends on a label and there is no
  gate. The per-fact `fact_info` of a baseline counts a fact as stored when a written text equals or contains it.
* **BM25 is ours (numpy).** Mem0's default Qdrant store does the keyword search with fastembed's `Qdrant/bm25` sparse vectors and Qdrant's
  IDF modifier. We compute `score(q, d) = sum over the unique query tokens of IDF(t) * tf * (k + 1) / (tf + k * (1 - b + b * |d| / avg_len))`
  with `k = 1.2`, `b = 0.75`, `avg_len = 256` (fastembed's defaults) and `IDF = ln(1 + (N - n + 0.5) / (n + 0.5))` over the user's active
  memories. Not reproduced: fastembed's stemmer and stop-word list (we lower-case, split on alphanumerics and drop a short fixed list of
  English stop words).
* **Lemmatisation** (`mem0/utils/lemmatization.py`, spaCy) is replaced by the same lower-casing and stop-word removal (Mem0 itself falls
  back to the raw text when spaCy is missing).
* **The turn-to-message mapping** (ours): an `assistant` speaker becomes role `assistant`, `user` / `human` role `user`, any other speaker
  (a named LoCoMo speaker) a `user` message whose content starts with `"<name>: "`.
* **Non-dict entries** in the LLM output of the additive extraction are ignored (the source would raise).

## Left out (state this in the paper)

* **Graph store / graph memory** (`Memory._add_to_graph`, `enable_graph`, `self.graph`; v1.0.11 `main.py` 271-278, 458-471, 708-717).
* **Entity linking and the entity boost** (v2.0.0 phase 7 of `add()`, `main.py` 865-955; `_compute_entity_boosts` 1432-1491;
  `mem0/utils/entity_extraction.py`; the entity store). `entity_boosts` is always empty, so `max_possible` is 2.0 when a BM25 signal exists
  and 1.0 otherwise.
* **Vision** (`parse_vision_messages`, `enable_vision`), **procedural memory** (`memory_type="procedural_memory"`, `_create_procedural_memory`),
  **agent memory extraction** (`AGENT_MEMORY_EXTRACTION_PROMPT`, `AGENT_CONTEXT_SUFFIX`, `_should_use_agent_memory_extraction`).
* **Custom prompts and instructions** (`custom_fact_extraction_prompt`, `custom_update_memory_prompt`, `custom_instructions`,
  `use_input_language`), the `summary` and `recently_extracted_memories` inputs of the additive prompt (the source's `add()` passes neither).
* **Metadata, `agent_id` / `run_id` scoping**, advanced metadata filters, the NONE-branch session-id update (v1 `main.py` 668-694),
  `infer=False`, the reranker, telemetry, the async variants, `get` / `get_all` / `update` / `delete` / `history` of the public API.
* **`linked_memory_ids` and `attributed_to`** returned by the additive extraction are not stored (the v2.0.0 `add()` stores
  `attributed_to` in the payload and ignores the links; neither is used by anything we measure).
* The v1.0.11 **`search()` used by `mem0_crud`'s answers** is reproduced only in its retrieval parameters: `Memory.search` defaults to
  `limit=100, threshold=None` (`main.py` 867-878, line range as given by the project owner, not re-checked against the tag), so
  `Mem0Crud.ask` calls `store.search(user_id, question, 100, apply_floor=False)`: up to 100 memories, no similarity threshold, and
  `store.min_similarity` is ignored. This differs from every other arm (`answer_top_k` with the floor) on purpose, because it is Mem0's own
  retrieval; the answerer prompt is still ours. Omitted: Mem0's v1 reranking / filters / graph relations in `search()`.
