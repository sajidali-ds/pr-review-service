"""Try the diff pipeline on a .diff file without any network calls.

python scripts/preview_diff.py my.diff
git diff main | python scripts/preview_diff.py -
python scripts/preview_diff.py my.diff --budget 800 --show-chunk 0
"""

import argparse
import sys

from app.services.chunker import DiffChunker
from app.services.diff_pipeline import build_review_input
from app.services.file_filter import FilterConfig
from app.services.token_counter import EstimatingTokenCounter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="path to a unified diff, or - for stdin")
    parser.add_argument("--budget", type=int, default=6000, help="tokens per chunk")
    parser.add_argument("--show-chunk", type=int, help="print the text of this chunk")
    args = parser.parse_args()

    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    result = build_review_input(
        text,
        [],
        filter_config=FilterConfig(),
        chunker=DiffChunker(EstimatingTokenCounter(), max_tokens=args.budget),
    )

    print(f"\nRANKED ({len(result.ranked)} files, riskiest first)")
    for r in result.ranked:
        print(f"  {r.score:>4}  {r.file.path}  (+{r.file.additions}/-{r.file.deletions})")
        for reason in r.reasons:
            print(f"          - {reason}")
    print(f"\nSKIPPED ({len(result.skipped)})")
    for s in result.skipped:
        print(f"  {s.reason:<18} {s.path}")
    print(f"\nCHUNKS ({len(result.chunks)}, budget {args.budget} tokens each)")
    for c in result.chunks:
        where = ", ".join(
            f"{p.path}:{p.new_start}-{p.new_end}"
            + (f" [part {p.part_index}/{p.part_count}]" if p.part_count > 1 else "")
            for p in c.pieces
        )
        print(f"  #{c.index}  {c.tokens:>5} tokens  {where}")
    if args.show_chunk is not None:
        print("\n" + result.chunks[args.show_chunk].text)


if __name__ == "__main__":
    main()
