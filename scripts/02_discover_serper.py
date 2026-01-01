"""
doctoralia_discover_serper.py

Phase 1b: Search-based recall top-up using Serper.dev (Google results via API).

Catches Doctoralia Q&A pages where GLP-1 terms appear in the question body
but not the URL slug (missed by Phase 1 sitemap filtering).

Setup:
  1. Sign up at serper.dev (free tier: 2,500 queries)
  2. Copy your API key from the dashboard
  3. Export it:
       export SERPER_API_KEY="your-key-here"

Usage:
    python doctoralia_discover_serper.py \
        --existing candidates.jsonl \
        --output candidates_serper.jsonl

    # Then merge:
    cat candidates.jsonl candidates_serper.jsonl | \
        python3 -c "
import sys, json
seen = set()
for line in sys.stdin:
    obj = json.loads(line)
    if obj['url'] not in seen:
        seen.add(obj['url'])
        print(line, end='')
" > candidates_merged.jsonl

Budget: ~25 keywords × up to 5 pages = ~125 queries. Well within free tier.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx

SERPER_ENDPOINT = "https://google.serper.dev/search"

# Each query gets "site:doctoralia.com.br/perguntas-respostas" prepended
QUERIES: list[str] = [
    # Brand names
    "ozempic", "mounjaro", "wegovy", "zepbound",
    "saxenda", "trulicity", "victoza", "rybelsus",
    # Generic names
    "semaglutida", "tirzepatida", "liraglutida", "dulaglutida",
    # Drug class
    "análogo GLP-1", "análogos de GLP-1", "agonista GLP-1",
    # Colloquial / indirect
    "caneta para emagrecer", "canetinha emagrecer",
    "caneta para diabetes", "caneta semaglutida",
    # Symptom-adjacent
    "injeção para emagrecer", "injetável para obesidade",
    "medicamento para obesidade caneta",
    # Compounded (big in Brazil)
    "manipulado semaglutida", "semaglutida manipulada",
    "ozempic manipulado",
]

SITE_SCOPE = "site:doctoralia.com.br/perguntas-respostas"


@dataclass
class SerperCandidate:
    url: str
    slug: str
    lastmod: str | None
    matched_keywords: list[str]
    source: str
    title: str
    snippet: str


def load_existing_urls(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    urls = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                urls.add(obj["url"])
    return urls


def slug_from_url(url: str) -> str:
    m = re.search(r"/perguntas-respostas/([^/?#]+)", url)
    return m.group(1) if m else ""


def search_serper(
    client: httpx.Client,
    query: str,
    api_key: str,
    page: int = 1,
    num: int = 10,
    gl: str = "br",
    hl: str = "pt-br",
) -> dict:
    """Single Serper request. Free tier supports num=10."""
    payload = {
        "q": f"{SITE_SCOPE} {query}",
        "gl": gl,
        "hl": hl,
        "num": num,
        "page": page,
    }
    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }
    r = client.post(SERPER_ENDPOINT, json=payload, headers=headers, timeout=30)
    if r.status_code >= 400:
        print(f"    Serper error {r.status_code}: {r.text}", file=sys.stderr)
        r.raise_for_status()
    return r.json()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1b: Serper.dev recall top-up")
    parser.add_argument(
        "--existing", type=Path, default=None,
        help="Path to Phase 1 candidates.jsonl for deduplication",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("candidates_serper.jsonl"),
        help="Output JSONL file for new candidates",
    )
    parser.add_argument(
        "--delay", type=float, default=1.5,
        help="Delay between API calls in seconds",
    )
    parser.add_argument(
        "--num-results", type=int, default=10,
        help="Results per query (default 10, free tier limit)",
    )
    parser.add_argument(
        "--start-from", type=int, default=0,
        help="Skip the first N keywords (for resuming)",
    )
    args = parser.parse_args(argv)

    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        print(
            "Error: set SERPER_API_KEY environment variable.\n"
            "Sign up at serper.dev (free: 2,500 queries).",
            file=sys.stderr,
        )
        return 1

    existing = load_existing_urls(args.existing)
    print(f"Loaded {len(existing):,} existing URLs for dedup", file=sys.stderr)

    queries_to_run = QUERIES[args.start_from:]
    total_new = 0
    total_dupes = 0
    total_queries_used = 0
    per_keyword: dict[str, int] = {}

    with httpx.Client(follow_redirects=True) as client, \
         args.output.open("a", encoding="utf-8") as out:

        for i, query in enumerate(queries_to_run):
            qi = i + args.start_from
            print(
                f"[{qi+1}/{len(QUERIES)}] Searching: {query!r}",
                file=sys.stderr,
            )

            try:
                data = search_serper(
                    client, query, api_key, num=args.num_results,
                )
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    print(f"    Rate limited, stopping.", file=sys.stderr)
                    break
                raise

            total_queries_used += 1
            organic = data.get("organic", [])
            new_in_query = 0

            for item in organic:
                url = item.get("link", "")
                if "/perguntas-respostas/" not in url:
                    continue
                if url in existing:
                    total_dupes += 1
                    continue

                existing.add(url)
                slug = slug_from_url(url)
                candidate = SerperCandidate(
                    url=url,
                    slug=slug,
                    lastmod=None,
                    matched_keywords=[query],
                    source="serper",
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                )
                out.write(json.dumps(asdict(candidate), ensure_ascii=False))
                out.write("\n")
                total_new += 1
                new_in_query += 1
                per_keyword[query] = per_keyword.get(query, 0) + 1

            print(
                f"         {len(organic)} results, {new_in_query} new",
                file=sys.stderr,
            )
            time.sleep(args.delay)

    print(f"\n--- Summary ---", file=sys.stderr)
    print(f"API queries used:  {total_queries_used}", file=sys.stderr)
    print(f"New URLs found:    {total_new}", file=sys.stderr)
    print(f"Duplicates skipped:{total_dupes}", file=sys.stderr)
    if per_keyword:
        print(f"\nNew URLs per query:", file=sys.stderr)
        for kw, n in sorted(per_keyword.items(), key=lambda kv: -kv[1]):
            print(f"  {kw:40s} {n:>5}", file=sys.stderr)
    print(f"\nWrote to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
