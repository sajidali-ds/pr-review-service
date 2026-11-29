"""Run the single-pass LLM review on a .diff file.

python scripts/review_diff.py my.diff --dry-run     # print the prompt, no API call
GROQ_API_KEY=sk-... python scripts/review_diff.py my.diff
"""

import argparse
import asyncio
import os
import sys

from app.clients.llm.groq_client import GroqLLMClient
from app.services.chunker import DiffChunker
from app.services.diff_pipeline import build_review_input
from app.services.file_filter import FilterConfig
from app.services.llm_reviewer import ChunkReviewer
from app.services.pricing import PriceBook
from app.services.prompt_loader import load_prompts
from app.services.token_counter import EstimatingTokenCounter

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="path to a unified diff, or - for stdin")
    parser.add_argument("--budget", type=int, default=6000, help="tokens per chunk")
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"))
    parser.add_argument(
        "--dry-run", action="store_true", help="print the prompt, do not call the API"
    )
    args = parser.parse_args()

    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    review_input = build_review_input(
        text,
        [],
        filter_config=FilterConfig(),
        chunker=DiffChunker(EstimatingTokenCounter(), max_tokens=args.budget),
    )
    prompts = load_prompts(args.prompt_version)

    if args.dry_run:
        print("===== SYSTEM =====\n" + prompts.system)
        for chunk in review_input.chunks:
            print(
                f"\n===== USER MESSAGE (chunk {chunk.index + 1}/{len(review_input.chunks)}) ====="
            )
            print(prompts.build_user_message(chunk.text, chunk.index + 1, len(review_input.chunks)))
        return

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("Set GROQ_API_KEY, or use --dry-run")
    llm = GroqLLMClient(api_key, args.model)
    try:
        reviewer = ChunkReviewer(llm, prompts)
        run = await reviewer.review_chunks(review_input.chunks)
    finally:
        await llm.aclose()

    print(f"\nCOMMENTS ({len(run.comments)})")
    for c in sorted(run.comments, key=lambda c: (SEVERITY_ORDER[c.severity], -c.confidence)):
        print(f"  [{c.severity}/{c.category} {c.confidence:.2f}] {c.file}:{c.line}")
        print(f"      {c.comment}")
    print(f"\nCALLS ({len(run.calls)})")
    for call in run.calls:
        print(
            f"  chunk {call.chunk_index} attempt {call.attempt} {call.status:<14} {call.model} "
            f"in={call.input_tokens} out={call.output_tokens} {call.latency_ms}ms"
        )
    for index in run.failed_chunks:
        error = next(r.error for r in run.chunk_reviews if r.chunk_index == index)
        print(f"\nFAILED chunk {index}: {error}")
    cost = PriceBook.default().cost_of_calls(run.calls)
    price = f"${cost.total}" if cost.total is not None else "unknown (model has no price)"
    print(f"\nTOTAL in={run.input_tokens} out={run.output_tokens} {run.latency_ms}ms cost={price}")


if __name__ == "__main__":
    asyncio.run(main())
