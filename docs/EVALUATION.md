# Evaluation report

## Setup

- **Test set:** 12 fixed topics in `evals/topics.json`. Each topic lists four aspects a good report should cover.
- **Report size:** 3 sections per report (to fit the free-tier rate limit of 8,000 tokens a minute).
- **Writer model:** whatever `LLM_PROVIDER` / `LLM_MODEL` say in `.env`. **Judge model:** `EVAL_JUDGE`
  (`provider:model`), which should be a different model family so the system does not grade its own work.
- **Same evidence for both versions:** searches and fetched pages are cached on disk, so v1 and v2 read the same pages.
- **Chatbot questions:** for each report, the planner's own questions for the first two written sections (answerable)
  and two unrelated questions (must be refused).

Run it:

```bash
uv run python -m evals.run --label v2 --check    # only checks keys and that both models answer
uv run python -m evals.run --label v1 --no-verify --retrieval dense
uv run python -m evals.run --label v2
uv run python -m evals.compare v1 v2
```

Every run starts with the same check and stops with a named reason if a key is missing or a model does not
answer. The runner skips topics that are already in the result file, so it can be stopped and continued.

## The two versions

| | v1 (baseline) | v2 (full system) |
|---|---|---|
| Claim verification | off: every sentence the writer produces is kept | on: local check, LLM judge for unsure sentences, one rewrite |
| Chat retrieval | dense | hybrid (dense + BM25, reciprocal rank fusion) |

## How each metric is computed

| Metric | Method |
|---|---|
| Citation validity: URL resolves | Live HTTP request to every cited URL. |
| Citation validity: source supports the claim | Judge sees each cited sentence with the passages of the sources it cites. Share judged supported. |
| Groundedness | Same judgement over all sentences. A sentence with no citation counts as not grounded. Hallucination rate is 1 minus this. |
| Coverage | Judge checks each of the topic's four expected aspects against the report text. |
| Source diversity | Unique domains divided by cited sources. |
| Structure and readability | Judge scores clarity, organisation and flow from 1 to 5. Reported as the total out of 15, scaled to 0..1. |
| Faithfulness, answer relevancy | Judge sees question, answer and the retrieved sections. |
| Context recall | 1 if any retrieved chunk comes from the section the question was planned for. |
| Context precision | Share of retrieved chunks that come from that section. This is strict: a chunk from a neighbouring section that also answers the question counts as a miss. |
| "I don't know" handling | Out-of-scope questions must get a refusal. |
| Answerable questions answered | Share of in-scope questions the chatbot did not refuse. |
| Latency, tokens, calls, cost | Measured by a callback during the run. Cost uses list prices. |

## Results

No results yet. The earlier readings were deleted so the numbers can be taken again from scratch.
After running the three commands above, paste the table printed by `evals.compare` here.

## Files

| File | What it does |
|---|---|
| `evals/topics.json` | The 12 topics and the aspects each report should cover. |
| `evals/run.py` | Writes a report for each topic, scores it, and saves to `evals/results/<label>.json`. |
| `evals/metrics.py` | Computes the report and chatbot metrics for one report. |
| `evals/judges.py` | The four LLM-judge prompts: claims, coverage, readability, chat answer. |
| `evals/compare.py` | Averages the topics every version finished and prints the comparison table. |

## LangSmith

Every run is traced to the project named in `LANGSMITH_PROJECT`.

- Filter by tag `researchpilot` for product runs, `eval` plus `v1` or `v2` for eval runs.
- Research runs carry `report_id` in metadata, chat runs carry `session_id`.
- Useful traces to screenshot: one `research_research` run (shows the parallel `section` fan-out with
  `section_search`, `section_read`, `section_write`, `section_verify`), one `research_revision` run (shows a single
  section re-running), one `analysis` run, and one `chat_turn` with a retriever run inside it.
