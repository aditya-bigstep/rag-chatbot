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

Run on 1 December 2026. All 12 topics were scored in both versions. Writer: `gemini-3.5-flash-lite`.
Judge: `openai:gpt-4o-mini`. Scores are averages over the 12 topics, from 0 to 1 unless a unit is given.

| Metric | v1 | v2 |
|---|---:|---:|
| Citation validity: URL resolves | 1.00 | 1.00 |
| Citation validity: source supports the claim | 0.87 | 0.88 |
| Groundedness (supported sentences) | 0.83 | 0.88 |
| Hallucination rate (lower is better) | 0.17 | 0.12 |
| Uncited sentences per report (lower is better) | 1.42 | 0.00 |
| Coverage of expected aspects | 1.00 | 0.98 |
| Source diversity (unique domains / sources) | 0.97 | 0.95 |
| Structure and readability (rubric) | 0.72 | 0.65 |
| Sentences per report | 33 | 27 |
| Sentences removed by verification | 0.00 | 5.08 |
| Chat faithfulness | 0.79 | 0.88 |
| Chat answer relevancy | 0.79 | 0.96 |
| Context precision | 0.36 | 0.36 |
| Context recall | 1.00 | 1.00 |
| Correct refusals (out-of-scope questions) | 1.00 | 1.00 |
| Answerable questions answered | 0.75 | 0.88 |
| Latency per report (s) | 22 | 49 |
| LLM calls per report | 4.00 | 11 |
| Input tokens per report | 3649 | 6298 |
| Output tokens per report | 905 | 1597 |
| Estimated cost per report (USD) | 0.0032 | 0.0035 |
| Search calls per report | 6.00 | 6.00 |
| Pages read per report | 12 | 11 |

### What changed and what we learned

- **Verification makes reports more trustworthy.** v2 removes about 5 sentences per report. The hallucination
  rate falls from 17% to 12%, and no sentence is left without a citation (v1 averages 1.42 per report).
- **The chatbot improves.** Faithfulness rises from 0.79 to 0.88, answer relevancy from 0.79 to 0.96, and the
  share of in-scope questions it answers from 0.75 to 0.88. Out-of-scope questions are refused every time in
  both versions.
- **The price is time and calls.** A v2 report takes 49 seconds against 22, and uses 11 model calls against 4.
- **Reports read slightly worse.** Readability drops from 0.72 to 0.65 and coverage from 1.00 to 0.98, because
  removing unsupported sentences leaves shorter sections with less connecting text.
- **Hybrid retrieval did not improve context precision.** It is 0.36 in both versions. Recall is 1.00 in both,
  so the right section is always retrieved, along with chunks from neighbouring sections.

### Limits of this run

- The cost row is a rough guess: `app/research/usage.py` has no list price for `gemini-3.5-flash-lite`.
- The Gemini free-tier daily quota ran out late in the v2 run. Two topics failed and were rerun on a second
  key. Some sections of the topics written just before that may have come from the fallback model
  (`LLM_FALLBACK_MODEL`); this was not checked.
- One run per version, so differences of a few points (for example 0.87 against 0.88) are within noise.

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
