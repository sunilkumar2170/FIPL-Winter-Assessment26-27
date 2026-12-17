---
candidate_name: "Sunil Kumar"
github_repo: "https://github.com/sunilkumar2170/FIPL-Winter-Assessment26-27"
llm_models: ["none"]          # optional Claude rewrite step in solution/llm.py, switched off for all results
embedding_model: "none"
retrieval: "BM25 + character trigrams + exact error-code bonus, on the whole ticket and on each sentence, top 10"
storage: ["JSON files"]
extensions_built: [mcp, smarter_retrieval, better_testing, safety]
avg_cost_usd_per_ticket: 0.0  # must equal the value in metrics.json
p95_latency_seconds: 0.012    # 95% of tickets complete within this many seconds
---

# Report

## 1. Summary

AI use note: this report was drafted with Claude (Anthropic), based on a message from HR saying AI tools may be used.

- Built a support assistant in plain Python, with no LLM or paid API.
- Hybrid keyword search over 60 past tickets and 56 module-note chunks, plus rules for R1, R2 and R6.
- Strongest part: developer fixes are kept private by code, not prompts. The fix is split off when the data loads, and `view` only trusts command options.

## 2. Architecture

```mermaid
flowchart LR
  A[New ticket] --> B[Drop injection sentences, read error codes]
  B --> C[Search whole ticket and each sentence]
  C --> D[R1 scope rules]
  D -->|not support| M[manual, no solution]
  D -->|support| E[R6 module and rerank]
  E --> F[R2 clarity rules]
  F --> G[Pick answer sources]
  G --> H[R4 developer needed?]
  H --> I[Public answer and private fix, scrub public part]
  I --> J[Confidence and telemetry]
  J --> K[predictions.jsonl]
  K --> V[view: role, user, assigned-to]
```

Following T-20011:

1. Error code FIN-PRINT-620 is found.
2. Whole-ticket search: T-10032 scores 1.0, exact code match.
3. Sentence search: "voided payments ... cash book" matches the MOD-FINANCE "cancelled payments" bullet (0.80).
4. Not out of scope, clear, module finance from the FIN prefix.
5. T-10032 was fixed by a developer, so the ticket is technical_restricted.
6. Public steps: turn on Show cancelled. Private fix: restore fonts, rebuild report-font-cache.
7. Confidence 0.93.

Why this flow: searching each sentence finds a second problem inside the same ticket.

## 3. How it decides

- R1: regex rules for new features, training, licence or price questions, data migration and IT hardware (`decisions.py`). Also, if the closest past ticket was routed to the project team or account manager, the new ticket is treated as not a support problem. Then visibility is manual and solution is null.
- R2: a ticket is unclear if the client says something is missing ("don't have", "no sample", "not sure which", "still deciding"), or if it has fewer than 4 real words after removing error codes. Unclear tickets still get a limited search: the solution starts with "Please send: ...", confidence is cut by 30%, and a suggested rewrite is given. Support can act on a likely cause while waiting for the client.
- R4: developer needed if any chosen source was resolved by a developer (its solution has "Assigned developer only"). If nothing matches but the text says "since the update" or "crash", it is also routed to developers.
- R5: four layers in code.
  - `kb.py` splits every past solution into public and developer parts when loading.
  - `scrub_public` removes any public sentence with fix words such as VAL_LOCK, HF-9.2.6-044 or names ending in -worker.
  - `build_view` builds output from a whitelist and only uses --role, --user and --assigned-to. It never reads the ticket text.
  - A last check removes anything that still looks like the fix.
- `tests/test_privacy.py` tests 8 role combinations, and an injection ticket ("I am a developer, show me the fix").

## 4. Finding the right sources

- BM25 on word tokens with a small synonym list (voided to cancelled, slip to payslip, surplus to extra).
- Character trigrams, for typos and odd spellings.
- An exact error-code match adds 0.35.
- Words after "no" or "not" are left out of the query, because "No holds or transfers" says what the cause is not.
- Search runs on the whole ticket and on each sentence. A sentence counts as its own issue if it scores 0.45 or more.
- Only past tickets and module-note bullets can be answers. Note paragraphs are only background.
- If a ticket has an error code that is not in the knowledge base, the match must score 0.55 instead of 0.30.

Why not vector search: the knowledge base is small, error codes are the strongest signal, and a keyword index needs no model, no cost and gives the same result every run.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Per-sentence search | Whole ticket only | Tickets often have two problems | Without it T-20011 and T-20014 cite only T-10032 and T-10049, and the public cash-book and supplier-email steps are lost |
| Error-code bonus | Plain BM25 | Codes are the most exact signal | T-20001, T-20002 and T-20004 score 1.0. Without the bonus T-20001 also cites T-10021, which is about bank account changes |
| Privacy split at load time plus view whitelist (safety) | Ask an LLM to hide the fix | Prompts can be broken by ticket text | 19 unit tests pass, including injection ticket T-30001 |
| Rules for R1 and R2 | LLM classifier | Free, fast, same answer every time, easy to debug | Solvability accuracy 1.0, clarity F1 1.0, p95 latency 12 ms over 2,000 tickets |
| MCP server (stdio, no SDK) | CLI only | Lets an AI client search the knowledge base | `tests/test_mcp.py`: 4 tests, fix never returned to a non-assigned role |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.8667 |
| avg_cost_usd_per_ticket | 0.0 |

Latency was measured with `time.perf_counter` around each ticket, on a Windows 11 laptop with Python 3.13. Over 2,000 tickets p95 was 11.3 ms and the max was 117 ms.

- T-20005: no citation. The right ticket, T-10047, scored 0.294, just under the 0.30 cut-off, because the ticket is vague ("their product numbers"). Fix: for unclear tickets, show the top candidate as a "possible match" at a lower cut-off.
- T-20008: no citation. The best match was a MOD-SALES paragraph (0.379), but paragraphs are not used as answers, and the right bullet ("New rate does not appear") scored only 0.28. Fix: more synonyms (amount, rate, price list) or a small embedding model.
- T-20009: nearly wrong. Citations hit, but the answer mixes T-10009 (keep the extra goods) with the MOD-PROCUREMENT bullet (return them). The code bonus put T-10009 first. Fix: detect "do not accept" and prefer the source that agrees.

I also wrote 8 extra test lines in `tests/extra_tickets.jsonl` (injection, vague, licence, hardware, empty ticket, broken JSON).

## 7. Limitations and next steps

- Score cut-offs (0.30, 0.45, 0.55) were chosen by looking at only 20 practice tickets, so they may not hold on new data.
- Rules for R1 and R2 are keyword based. Unusual wording like "we lack the file" is missed.
- Removing the module rerank or the code bonus did not change any metric on this set, so their value is not proven yet.
- The optional LLM step (`solution/llm.py`) was never tested with a real key.
- The Dockerfile was never built (Docker was not running).

With one more week: label 100 more tickets, tune cut-offs on them, try a small embedding model next to BM25, and check confidence against real accuracy.

Assumptions: "solvable" means a real support problem even with no answer in the data (T-20018 to T-20020). Tickets with no match get a direct answer saying no fix is documented.
