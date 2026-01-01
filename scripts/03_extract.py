"""
doctoralia_extract.py

Phase 2: Fetch and parse Doctoralia Q&A pages.

Reads candidate URLs from Phase 1/1b, fetches each page (with caching),
parses the question + doctor answers, and writes structured JSONL.

Usage:
    # First: inspect one page to verify selectors work
    python doctoralia_extract.py \
        --input candidates_merged.jsonl \
        --output extracted.jsonl \
        --cache-dir html_cache \
        --inspect

    # Then: run the full extraction
    python doctoralia_extract.py \
        --input candidates_merged.jsonl \
        --output extracted.jsonl \
        --cache-dir html_cache

    # Resume after interruption (cached pages are skipped automatically)
    python doctoralia_extract.py \
        --input candidates_merged.jsonl \
        --output extracted.jsonl \
        --cache-dir html_cache

Dependencies:
    pip install httpx beautifulsoup4 lxml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, Tag

USER_AGENT = (
    "AcademicResearchBot/1.0 "
    "(+academic research on GLP-1 patient experience in Brazil; "
    "contact: anonymous@example.com)"
)

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DoctorAnswer:
    doctor_name: str | None
    doctor_name_hash: str | None  # SHA-256 for anonymization
    doctor_profile_url: str | None
    specialty: str | None
    city: str | None
    answer_text: str | None
    answer_char_count: int = 0


@dataclass
class QaRecord:
    url: str
    slug: str
    matched_keywords: list[str]
    source: str  # "sitemap" | "serper"
    scraped_at: str | None = None
    http_status: int | None = None

    # Parsed content
    question_title: str | None = None
    question_body: str | None = None
    num_answers: int = 0
    answers: list[dict] = field(default_factory=list)

    # Meta
    parse_errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fetching with cache
# ---------------------------------------------------------------------------

def url_to_cache_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


def fetch_page(
    client: httpx.Client,
    url: str,
    cache_dir: Path,
) -> tuple[str, int, bool]:
    """
    Fetch a page, using disk cache if available.
    Returns (html, http_status, was_cached).
    """
    key = url_to_cache_key(url)
    cached = cache_dir / f"{key}.html"
    meta_file = cache_dir / f"{key}.meta.json"

    if cached.exists():
        html = cached.read_text(encoding="utf-8")
        status = 200
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            status = meta.get("status", 200)
        return html, status, True

    try:
        r = client.get(url, timeout=30, follow_redirects=True)
        status = r.status_code
        html = r.text

        # Cache regardless of status (so we don't re-fetch 404s)
        cached.write_text(html, encoding="utf-8")
        meta_file.write_text(json.dumps({
            "url": url,
            "status": status,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "final_url": str(r.url),
        }), encoding="utf-8")

        return html, status, False

    except (httpx.HTTPError, httpx.TimeoutException) as e:
        # Cache the error so we skip on retry
        meta_file.write_text(json.dumps({
            "url": url,
            "status": 0,
            "error": str(e),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }), encoding="utf-8")
        return "", 0, False


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def hash_name(name: str | None) -> str | None:
    if not name:
        return None
    return hashlib.sha256(name.strip().lower().encode()).hexdigest()[:16]


def parse_qa_page(html: str, url: str) -> QaRecord:
    """
    Parse a Doctoralia Q&A page.

    The page structure (from DocPlanner platform) follows this pattern:
    - <h1> contains the question title
    - The question may have additional body text after the h1
    - Each doctor answer is a block containing:
      - Doctor name (as a link to their profile)
      - Specialty text
      - City text
      - Answer body text

    The selectors below are based on observed page structure. If they break,
    use --inspect mode to dump raw HTML and adjust.
    """
    soup = BeautifulSoup(html, "lxml")
    errors: list[str] = []

    # --- Question title ---
    h1 = soup.find("h1")
    question_title = h1.get_text(strip=True) if h1 else None
    if not question_title:
        errors.append("no_h1_found")

    # --- Question body (if any, beyond the title) ---
    # On Doctoralia, the question body is often just the h1 title itself,
    # but sometimes there's additional text. We look for text between
    # the h1 and the first answer block.
    question_body = None

    # --- Doctor answers ---
    answers: list[DoctorAnswer] = []

    # Strategy 1: Look for structured answer containers
    # DocPlanner uses various class patterns; we try multiple selectors.
    answer_blocks = _find_answer_blocks(soup)

    if answer_blocks:
        for block in answer_blocks:
            answer = _parse_answer_block(block)
            if answer and answer.answer_text:
                answers.append(answer)
    else:
        # Strategy 2: Fallback — find doctor profile links and extract
        # surrounding context
        answers = _fallback_parse(soup)
        if not answers:
            errors.append("no_answers_parsed")

    return QaRecord(
        url=url,
        slug=_slug_from_url(url),
        matched_keywords=[],  # filled from input data
        source="",            # filled from input data
        scraped_at=datetime.now(timezone.utc).isoformat(),
        question_title=question_title,
        question_body=question_body,
        num_answers=len(answers),
        answers=[asdict(a) for a in answers],
        parse_errors=errors,
    )


def _find_answer_blocks(soup: BeautifulSoup) -> list[Tag]:
    """
    Try multiple CSS selectors to find answer container elements.
    DocPlanner's HTML varies slightly across versions; we try from
    most specific to most general.
    """
    # Selector candidates — adjust based on --inspect output
    selectors = [
        '[data-id="answer"]',
        '[data-test-id="answer"]',
        ".answer-card",
        ".qa-answer",
        ".media.answer",
        'div[itemtype*="Answer"]',       # schema.org markup
        'div[itemprop="suggestedAnswer"]',
        'div[itemprop="acceptedAnswer"]',
    ]
    for sel in selectors:
        blocks = soup.select(sel)
        if blocks:
            return blocks

    # Heuristic: find all links to doctor profiles and get their
    # parent containers.
    # Doctor profile URLs follow: /doctor-name/specialty/city
    doctor_links = soup.select('a[href*="/endocrinologista/"], '
                                'a[href*="/nutrologo/"], '
                                'a[href*="/medico-clinico-geral/"], '
                                'a[href*="/nutricionista/"]')
    if doctor_links:
        # Walk up to find a common container for each answer
        containers = []
        for link in doctor_links:
            # Go up until we find a block-level parent that contains
            # enough text to be an answer
            parent = link.parent
            for _ in range(8):  # max depth
                if parent is None or parent.name in ("body", "html", "[document]"):
                    break
                text = parent.get_text(strip=True)
                if len(text) > 100 and "Agendar consulta" in text:
                    containers.append(parent)
                    break
                parent = parent.parent
        return containers

    return []


def _parse_answer_block(block: Tag) -> DoctorAnswer | None:
    """Extract doctor info and answer text from an answer container."""

    # Doctor name: usually in a link to their profile
    doc_name = None
    doc_url = None
    doc_link = block.select_one('a[href*="/endocrinologista/"], '
                                 'a[href*="/nutrologo/"], '
                                 'a[href*="/medico-clinico-geral/"], '
                                 'a[href*="/nutricionista/"], '
                                 'a[href*="/psiquiatra/"], '
                                 'a[href*="/cardiologista/"]')
    if not doc_link:
        # Broader: any link that looks like a doctor profile
        # Profile URLs: /name/specialty/city
        for a in block.find_all("a", href=True):
            href = a["href"]
            if (href.startswith("https://www.doctoralia.com.br/") and
                href.count("/") >= 4 and
                "perguntas-respostas" not in href and
                "pesquisa" not in href and
                "#" not in href.split("/")[-1]):
                doc_link = a
                break

    if doc_link:
        doc_name = doc_link.get_text(strip=True)
        doc_url = doc_link.get("href")

    # Specialty and city: extract from the doctor profile URL which is
    # the most reliable source. URL pattern: /name/specialty/city
    specialty = None
    city = None

    if doc_url:
        parts = doc_url.rstrip("/").split("/")
        # e.g. ["https:", "", "www.doctoralia.com.br", "name", "specialty", "city"]
        if len(parts) >= 3:
            city = parts[-1].replace("-", " ").title()
            raw_spec = parts[-2].replace("-", " ")
            # Map URL slugs to proper Portuguese specialty names
            spec_map = {
                "endocrinologista": "Endocrinologista",
                "nutrologo": "Nutrólogo",
                "nutricionista": "Nutricionista",
                "medico clinico geral": "Médico clínico geral",
                "cardiologista": "Cardiologista",
                "psiquiatra": "Psiquiatra",
                "dermatologista": "Dermatologista",
                "ginecologista": "Ginecologista",
                "urologista": "Urologista",
                "gastroenterologista": "Gastroenterologista",
                "pneumologista": "Pneumologista",
                "reumatologista": "Reumatologista",
                "pediatra": "Pediatra",
                "geriatra": "Geriatra",
                "cirurgiao geral": "Cirurgião geral",
                "cirurgiao bariatrico": "Cirurgião bariátrico",
                "ortopedista traumatologista": "Ortopedista",
                "oftalmologista": "Oftalmologista",
                "otorrino": "Otorrinolaringologista",
                "oncologista": "Oncologista",
                "nefrologista": "Nefrologista",
                "hepatologista": "Hepatologista",
            }
            specialty = spec_map.get(raw_spec, raw_spec.title())

    # Also try to find specialty in text nodes for compound specialties
    # like "Endocrinologista, Médico clínico geral"
    for el in block.find_all(string=True):
        t = el.strip()
        if not t or len(t) > 100:
            continue
        if ", " in t and any(kw in t.lower() for kw in
                            ("endocrinologista", "nutrólogo", "nutricionista",
                             "clínico geral", "médico clínico", "cardiologista")):
            specialty = t  # prefer the compound version
            break

    # Answer text: the main text content, excluding doctor name/specialty/nav
    answer_text = _extract_answer_text(block, doc_name, specialty, city)

    return DoctorAnswer(
        doctor_name=doc_name,
        doctor_name_hash=hash_name(doc_name),
        doctor_profile_url=doc_url,
        specialty=specialty,
        city=city,
        answer_text=answer_text,
        answer_char_count=len(answer_text) if answer_text else 0,
    )


def _extract_answer_text(block: Tag, doc_name: str | None, specialty: str | None, city: str | None = None) -> str | None:
    """
    Extract the actual answer text from a block, filtering out
    navigation elements, doctor metadata, and boilerplate.
    """
    # Remove known non-content elements
    for tag in block.find_all(["script", "style", "noscript", "img", "svg"]):
        tag.decompose()

    # Remove "Agendar consulta" links and surrounding elements
    for a in block.find_all("a"):
        if "Agendar consulta" in a.get_text():
            parent = a.parent
            if parent and parent.name in ("div", "span", "p"):
                parent.decompose()
            else:
                a.decompose()

    # Remove "Mostrar especialistas" / "Como funciona?" promo blocks
    for a in block.find_all("a"):
        text = a.get_text(strip=True)
        if text in ("Mostrar especialistas", "Como funciona?"):
            parent = a.parent
            for _ in range(4):
                if parent and parent.name in ("div", "section", "aside"):
                    parent.decompose()
                    break
                if parent:
                    parent = parent.parent

    full_text = block.get_text("\n", strip=True)

    # Remove doctor name and specialty from the beginning
    lines = full_text.split("\n")
    content_lines = []
    skip_patterns = {"Agendar consulta", "Mostrar especialistas",
                     "Como funciona?", "Tire todas as dúvidas",
                     "Se precisar de aconselhamento",
                     "consulta online", "Mostrar especialis"}

    # Build list of substrings to strip from lines (handles concatenation)
    strip_parts: list[str] = []
    if doc_name:
        strip_parts.append(doc_name)
    if specialty:
        strip_parts.append(specialty)
    if city:
        strip_parts.append(city)

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Strip concatenated metadata from the line
        # e.g. "Dra. NameEndocrinologistaPorto AlegreActual answer..."
        cleaned = line
        for part in strip_parts:
            if cleaned.startswith(part):
                cleaned = cleaned[len(part):].strip()
            # Also handle variations with comma/space
            for prefix in (part + ",", part + ", "):
                if cleaned.startswith(prefix):
                    cleaned = cleaned[len(prefix):].strip()

        if not cleaned:
            continue
        if any(pat in cleaned for pat in skip_patterns):
            continue
        # Skip very short lines that are likely UI elements
        if len(cleaned) < 5 and not any(c.isalpha() for c in cleaned):
            continue
        content_lines.append(cleaned)

    text = "\n".join(content_lines).strip()
    return text if text else None


def _fallback_parse(soup: BeautifulSoup) -> list[DoctorAnswer]:
    """
    Fallback parser when structured selectors fail.
    Looks for doctor profile links and tries to extract answers
    from surrounding text.
    """
    answers = []
    seen_names = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        name = a.get_text(strip=True)

        # Filter for doctor profile links
        if not href.startswith("https://www.doctoralia.com.br/"):
            continue
        if "perguntas-respostas" in href or "pesquisa" in href:
            continue
        if not name or name in ("Agendar consulta", "Mostrar especialistas"):
            continue
        # Doctor names start with "Dr." or "Dra."
        if not (name.startswith("Dr.") or name.startswith("Dra.") or
                name.startswith("Dr ") or name.startswith("Dra ")):
            continue
        if name in seen_names:
            continue
        seen_names.add(name)

        # Try to find answer text near this link
        parent = a.parent
        for _ in range(10):
            if parent is None:
                break
            text = parent.get_text(strip=True)
            if len(text) > 150:
                # Extract specialty and city from the profile URL
                # Pattern: https://www.doctoralia.com.br/name/specialty/city
                parts = href.rstrip("/").split("/")
                city = None
                specialty = None
                if len(parts) >= 3:
                    city = parts[-1].replace("-", " ").title()
                    raw_spec = parts[-2].replace("-", " ")
                    spec_map = {
                        "endocrinologista": "Endocrinologista",
                        "nutrologo": "Nutrólogo",
                        "nutricionista": "Nutricionista",
                        "medico clinico geral": "Médico clínico geral",
                        "cardiologista": "Cardiologista",
                        "psiquiatra": "Psiquiatra",
                        "dermatologista": "Dermatologista",
                        "ginecologista": "Ginecologista",
                        "urologista": "Urologista",
                        "gastroenterologista": "Gastroenterologista",
                        "pneumologista": "Pneumologista",
                        "reumatologista": "Reumatologista",
                        "pediatra": "Pediatra",
                        "geriatra": "Geriatra",
                        "cirurgiao geral": "Cirurgião geral",
                        "cirurgiao bariatrico": "Cirurgião bariátrico",
                        "ortopedista traumatologista": "Ortopedista",
                        "oftalmologista": "Oftalmologista",
                        "otorrino": "Otorrinolaringologista",
                        "oncologista": "Oncologista",
                        "nefrologista": "Nefrologista",
                        "hepatologista": "Hepatologista",
                    }
                    specialty = spec_map.get(raw_spec, raw_spec.title())

                # Clean the answer text: strip the concatenated metadata
                # prefix (name + specialty + city glued together) and
                # any boilerplate
                clean_text = _clean_answer_prefix(
                    text[:5000], name, specialty, city
                )

                answers.append(DoctorAnswer(
                    doctor_name=name,
                    doctor_name_hash=hash_name(name),
                    doctor_profile_url=href,
                    specialty=specialty,
                    city=city,
                    answer_text=clean_text,
                    answer_char_count=len(clean_text) if clean_text else 0,
                ))
                break
            parent = parent.parent

    return answers


def _clean_answer_prefix(
    text: str,
    doc_name: str | None,
    specialty: str | None,
    city: str | None,
) -> str | None:
    """
    Strip concatenated doctor metadata from the start of answer text.

    Doctoralia glues name + specialty + city together at the start of
    each answer block with no separators (e.g.
    "Dra. NameEndocrinologistaSão PauloActual answer starts here...").
    This function strips all three prefixes, handles compound specialties,
    and removes known boilerplate.
    """
    if not text:
        return None

    result = text.strip()

    # Strip doctor name prefix
    if doc_name and result.startswith(doc_name):
        result = result[len(doc_name):].lstrip()

    # Strip specialty prefix — may be single or compound
    # (e.g., "Endocrinologista" or "Endocrinologista, Médico clínico geral")
    if specialty:
        # Exact match
        if result.startswith(specialty):
            result = result[len(specialty):].lstrip()
        else:
            # Compound form: "Endocrinologista, Médico clínico geral"
            # Strip everything up to and including the next known delimiter
            # if the result starts with the base specialty
            base = specialty.split(",")[0].strip()
            if result.startswith(base):
                # Find end of specialty section (before city or answer text)
                # City is usually next; find the city string if known
                if city and city in result[:200]:
                    city_idx = result.find(city)
                    result = result[city_idx + len(city):].lstrip()
                    return _strip_boilerplate(result)
                # Otherwise just strip the base
                result = result[len(base):].lstrip()
                # Strip any leading ", Something" compound specialty fragment
                if result.startswith(","):
                    # Strip up to a capital letter that likely starts the city
                    # or the answer proper
                    for i in range(1, min(100, len(result))):
                        # Find transition from specialty text to next block
                        # (heuristic: consecutive capital after lowercase)
                        if (i > 5 and result[i].isupper() and
                            result[i-1].islower() and
                            result[i-1] != " "):
                            result = result[i:].lstrip()
                            break

    # Strip city prefix (accent-insensitive — URL city is accent-stripped,
    # HTML text preserves accents: "Sao Paulo" from URL vs "São Paulo" in text)
    if city:
        if result.startswith(city):
            result = result[len(city):].lstrip()
        else:
            # Try accent-insensitive match on the prefix
            import unicodedata
            def _no_accents(s: str) -> str:
                return "".join(
                    c for c in unicodedata.normalize("NFD", s)
                    if unicodedata.category(c) != "Mn"
                )
            norm_city = _no_accents(city).lower()
            # Check the first N chars of result against normalized city
            prefix_candidate = result[:len(city) + 5]  # small buffer
            norm_prefix = _no_accents(prefix_candidate).lower()
            if norm_prefix.startswith(norm_city):
                # Strip len(city) chars from original (accented) text
                # We need to find the actual length in the original string
                # since accented chars have the same visual length
                result = result[len(city):].lstrip()

    return _strip_boilerplate(result)


def _strip_boilerplate(text: str) -> str | None:
    """Remove known promo/boilerplate strings from the text."""
    boilerplate = [
        "Agendar consulta",
        "Tire todas as dúvidas durante a consulta online",
        "Se precisar de aconselhamento de um especialista, marque uma consulta online.",
        "Você terá todas as respostas sem sair de casa.",
        "Mostrar especialistas",
        "Como funciona?",
    ]
    for bp in boilerplate:
        text = text.replace(bp, " ")

    # Collapse multiple spaces and newlines
    import re
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else None


def _slug_from_url(url: str) -> str:
    import re
    m = re.search(r"/perguntas-respostas/([^/?#]+)", url)
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# Inspect mode
# ---------------------------------------------------------------------------

def inspect_page(html: str, url: str) -> None:
    """Print diagnostic info about page structure for selector tuning."""
    soup = BeautifulSoup(html, "lxml")

    print("=" * 72)
    print(f"INSPECT: {url}")
    print("=" * 72)

    # h1
    h1 = soup.find("h1")
    print(f"\n<h1>: {h1.get_text(strip=True) if h1 else 'NOT FOUND'}")

    # Count of answer-like patterns
    print(f"\nSchema.org Answer divs: {len(soup.select('div[itemprop*=\"Answer\"]'))}")
    print(f"data-id='answer': {len(soup.select('[data-id=\"answer\"]'))}")
    print(f"data-test-id='answer': {len(soup.select('[data-test-id=\"answer\"]'))}")

    # Doctor links
    dr_links = [a for a in soup.find_all("a", href=True)
                if a.get_text(strip=True).startswith(("Dr.", "Dra."))]
    print(f"Doctor links (Dr./Dra.): {len(dr_links)}")
    for a in dr_links[:5]:
        print(f"  - {a.get_text(strip=True)} -> {a['href']}")

    # Try our parser
    print("\n--- Parser output ---")
    record = parse_qa_page(html, url)
    print(f"Title: {record.question_title}")
    print(f"Answers parsed: {record.num_answers}")
    print(f"Parse errors: {record.parse_errors}")
    for i, ans in enumerate(record.answers):
        print(f"\n  Answer {i+1}:")
        print(f"    Doctor: {ans.get('doctor_name', '?')} ({ans.get('specialty', '?')})")
        print(f"    City: {ans.get('city', '?')}")
        text = ans.get("answer_text", "")
        preview = text[:200] + "..." if text and len(text) > 200 else text
        print(f"    Text ({ans.get('answer_char_count', 0)} chars): {preview}")

    print("\n" + "=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_candidates(path: Path) -> list[dict]:
    candidates = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                candidates.append(json.loads(line))
    return candidates


def load_already_extracted(path: Path) -> set[str]:
    """Load URLs already in the output file (for resume support)."""
    if not path.exists():
        return set()
    urls = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                urls.add(obj.get("url", ""))
    return urls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2: Extract Doctoralia Q&A pages")
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Candidates JSONL from Phase 1/1b (or merged)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("extracted.jsonl"),
        help="Output JSONL with full Q&A data",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("html_cache"),
        help="Directory for cached HTML files",
    )
    parser.add_argument(
        "--delay-min", type=float, default=2.0,
        help="Minimum delay between fetches (seconds)",
    )
    parser.add_argument(
        "--delay-max", type=float, default=4.0,
        help="Maximum delay between fetches (seconds)",
    )
    parser.add_argument(
        "--inspect", action="store_true",
        help="Fetch and inspect the first URL only (for selector debugging)",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Max pages to process (0 = no limit)",
    )
    args = parser.parse_args(argv)

    args.cache_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(args.input)
    print(f"Loaded {len(candidates):,} candidates from {args.input}", file=sys.stderr)

    already_done = load_already_extracted(args.output)
    print(f"Already extracted: {len(already_done):,}", file=sys.stderr)

    headers = {"User-Agent": USER_AGENT, "Accept": "text/html"}

    stats = {"fetched": 0, "cached": 0, "ok": 0, "errors": 0, "skipped": 0}

    with httpx.Client(headers=headers, follow_redirects=True) as client:

        # --- Inspect mode ---
        if args.inspect:
            c = candidates[0]
            url = c["url"]
            print(f"Fetching {url} ...", file=sys.stderr)
            html, status, was_cached = fetch_page(client, url, args.cache_dir)
            if not html:
                print(f"Failed to fetch (status={status})", file=sys.stderr)
                return 1
            inspect_page(html, url)
            return 0

        # --- Full extraction ---
        with args.output.open("a", encoding="utf-8") as out:
            to_process = [c for c in candidates if c["url"] not in already_done]
            if args.limit:
                to_process = to_process[:args.limit]
            total = len(to_process)

            print(f"To process: {total:,}", file=sys.stderr)

            for i, candidate in enumerate(to_process):
                url = candidate["url"]
                slug = candidate.get("slug", _slug_from_url(url))

                html, status, was_cached = fetch_page(client, url, args.cache_dir)

                if was_cached:
                    stats["cached"] += 1
                else:
                    stats["fetched"] += 1
                    # Polite delay (only for actual fetches)
                    delay = random.uniform(args.delay_min, args.delay_max)
                    time.sleep(delay)

                if not html or status != 200:
                    stats["errors"] += 1
                    # Write a minimal record so we don't retry
                    record = QaRecord(
                        url=url, slug=slug,
                        matched_keywords=candidate.get("matched_keywords", []),
                        source=candidate.get("source", "sitemap"),
                        scraped_at=datetime.now(timezone.utc).isoformat(),
                        http_status=status,
                        parse_errors=[f"http_{status}"],
                    )
                    out.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                    out.flush()
                    print(
                        f"  [{i+1}/{total}] FAIL {status} {slug[:60]}",
                        file=sys.stderr,
                    )
                    continue

                # Parse
                record = parse_qa_page(html, url)
                record.matched_keywords = candidate.get("matched_keywords", [])
                record.source = candidate.get("source", "sitemap")
                record.http_status = status

                out.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                out.flush()

                stats["ok"] += 1
                print(
                    f"  [{i+1}/{total}] OK {record.num_answers} answers | "
                    f"{slug[:50]}",
                    file=sys.stderr,
                )

    print(f"\n--- Summary ---", file=sys.stderr)
    print(f"Fetched (new):  {stats['fetched']}", file=sys.stderr)
    print(f"From cache:     {stats['cached']}", file=sys.stderr)
    print(f"Parsed OK:      {stats['ok']}", file=sys.stderr)
    print(f"Errors:         {stats['errors']}", file=sys.stderr)
    print(f"Output:         {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
