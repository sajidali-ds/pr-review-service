# Prompt versions

One folder per version (`v1`, `v2`, `v3`, ...). Select with `PROMPT_VERSION` (default `v2`).
Every review records the version it ran under (`reviews.prompt_version`,
`review_metrics.prompt_version`), and `GET /admin/stats` compares versions on cost and latency.

| Version | What it is |
|---|---|
| v1 | Original single-pass prompt. No tools. |
| v2 | v1 + instructions for the repository tools and `~` surrounding-code lines. |
| v3 | v2 tuned for precision: introduced-by-this-PR only, a check-before-reporting routine, calibrated confidence anchors, at most 10 comments per chunk. A hypothesis to measure, not a proven improvement. |

## Rules

- **Never edit a released version.** Add `v4` instead. Old reviews, metrics and cached
  answers all say "v2"; editing v2 would make that label lie. (If you edit anyway, the prompt
  fingerprint changes, so the response cache will not serve answers from the old wording.)
- A version needs `system.md`, `review.md`, `reminder.md` and `retry.md`. `tools.md` and
  `finalize.md` are optional (v2 and later) and fall back to defaults.
- Placeholders are `string.Template` style: `$chunk_index`, `$total_chunks`, `$nonce`,
  `$tools_section` (review.md); `$max_steps`, `$max_tool_calls` (tools.md); `$problem`
  (retry.md); `$reason` (finalize.md). The diff itself is never templated.
