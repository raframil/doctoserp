"""
doctoralia_discover.py

Phase 1 of the GLP-1 Doctoralia research pipeline.

Pulls the site's Q&A sitemaps (10 files, ~hundreds of thousands of URLs),
filters slugs against a GLP-1 keyword list, and writes candidates to JSONL
for downstream scraping.

Usage:
    python doctoralia_discover.py --output candidates.jsonl

Expected output (rough ballpark, depends on actual Q&A volume):
    Found 10 Q&A sitemaps
      fetching https://www.doctoralia.com.br/sitemap.question_and_answer.xml
      ...
    Scanned 487,231 Q&A URLs; 2,847 matched GLP-1 keywords (0.58%)
    Wrote candidates to candidates.jsonl

Notes:
  - Slug-based filtering has excellent precision (slug matches = intent
    matches) and high recall (question titles almost always name the drug).
  - For the last ~5-10% recall gap (drug mentioned only in question body),
    add a Google CSE pass in phase 1b.
  - Delay between sitemap fetches is conservative; robots.txt sets 1-2s
    for named bots.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator

import httpx

SITEMAP_INDEX = "https://www.doctoralia.com.br/sitemap.xml"
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

USER_AGENT = (
    "AcademicResearchBot/1.0 "
    "(+academic research on GLP-1 patient experience in Brazil; "
    "contact: anonymous@example.com)"
)

# Keywords matched against the URL slug after accent-stripping and lowercasing.
# Covers brand names, generic names (PT-BR and EN spellings), drug class
# identifiers, and Brazilian Portuguese colloquialisms.
KEYWORDS: tuple[str, ...] = (
    # Brand names
    "ozempic", "mounjaro", "wegovy", "zepbound", "saxenda",
    "trulicity", "victoza", "rybelsus",
    # Generic names
    "semaglutida", "semaglutide",
    "tirzepatida", "tirzepatide",
    "liraglutida", "liraglutide",
    "dulaglutida", "dulaglutide",
    "exenatida", "exenatide",
    # Drug class
    "glp-1", "glp 1", "glp1",
    "analogo-de-glp", "analogos-de-glp",
    "agonista-glp", "agonistas-glp",
    # Portuguese colloquialisms
    "canetinha", "caneta-emagrecedora",
    "caneta-para-emagrecer", "caneta-de-emagrecer",
)


@dataclass
class QaCandidate:
    url: str
    slug: str
    lastmod: str | None
    matched_keywords: list[str]


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def normalize(s: str) -> str:
    return strip_accents(s).lower()


def fetch_xml(client: httpx.Client, url: str) -> bytes:
    r = client.get(url, timeout=60)
    r.raise_for_status()
    return r.content


def iter_qa_sitemap_urls(client: httpx.Client) -> Iterator[str]:
    """Yield each Q&A sitemap URL from the top-level sitemap index."""
    xml = fetch_xml(client, SITEMAP_INDEX)
    root = ET.fromstring(xml)
    for sm in root.findall("sm:sitemap", SITEMAP_NS):
        loc = sm.findtext("sm:loc", namespaces=SITEMAP_NS)
        if loc and "question_and_answer" in loc:
            yield loc


def iter_urls_in_sitemap(
    client: httpx.Client, sitemap_url: str
) -> Iterator[tuple[str, str | None]]:
    """Yield (loc, lastmod) pairs from a single sitemap file."""
    xml = fetch_xml(client, sitemap_url)
    root = ET.fromstring(xml)
    for url_el in root.findall("sm:url", SITEMAP_NS):
        loc = url_el.findtext("sm:loc", namespaces=SITEMAP_NS)
        lastmod = url_el.findtext("sm:lastmod", namespaces=SITEMAP_NS)
        if loc:
            yield loc, lastmod


_SLUG_RE = re.compile(r"/perguntas-respostas/([^/?#]+)")


def slug_from_url(url: str) -> str:
    m = _SLUG_RE.search(url)
    return m.group(1) if m else ""


def match_keywords(slug: str) -> list[str]:
    norm = normalize(slug)
    return [kw for kw in KEYWORDS if normalize(kw) in norm]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", default="candidates.jsonl", type=Path,
        help="JSONL file to write matched candidates to",
    )
    parser.add_argument(
        "--delay", default=2.0, type=float,
        help="Seconds between sitemap fetches (default: 2.0)",
    )
    args = parser.parse_args(argv)

    headers = {"User-Agent": USER_AGENT, "Accept": "application/xml, text/xml"}
    total_urls = 0
    matches = 0
    per_keyword: dict[str, int] = {}

    with httpx.Client(headers=headers, follow_redirects=True) as client, \
         args.output.open("w", encoding="utf-8") as out:

        qa_sitemaps = list(iter_qa_sitemap_urls(client))
        print(f"Found {len(qa_sitemaps)} Q&A sitemaps", file=sys.stderr)

        for sm_url in qa_sitemaps:
            print(f"  fetching {sm_url}", file=sys.stderr)
            time.sleep(args.delay)
            for url, lastmod in iter_urls_in_sitemap(client, sm_url):
                total_urls += 1
                slug = slug_from_url(url)
                hits = match_keywords(slug)
                if hits:
                    matches += 1
                    for kw in hits:
                        per_keyword[kw] = per_keyword.get(kw, 0) + 1
                    candidate = QaCandidate(
                        url=url, slug=slug,
                        lastmod=lastmod, matched_keywords=hits,
                    )
                    out.write(json.dumps(asdict(candidate), ensure_ascii=False))
                    out.write("\n")

    pct = matches / max(total_urls, 1) * 100
    print(
        f"\nScanned {total_urls:,} Q&A URLs; "
        f"{matches:,} matched GLP-1 keywords ({pct:.2f}%)",
        file=sys.stderr,
    )
    print("\nTop keywords:", file=sys.stderr)
    for kw, n in sorted(per_keyword.items(), key=lambda kv: -kv[1]):
        print(f"  {kw:30s} {n:>6,}", file=sys.stderr)
    print(f"\nWrote candidates to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
