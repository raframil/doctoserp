# GLP-1 Doctoralia Research Pipeline

Reproducible pipeline for extracting and classifying patient questions and physician answers about GLP-1 receptor agonists (semaglutide, tirzepatide, liraglutide, etc.) from the Brazilian medical Q&A platform Doctoralia.

The Doctoralia corpus serves as a **formative empirical study** (DSR phase 1: problem identification) that grounds the requirements of the proposed digital platform.

## Overview

The pipeline is organized as five sequential phases:

| Phase | Script | Purpose | Output |
|-------|--------|---------|--------|
| 1   | `scripts/01_discover_sitemap.py` | Walk Doctoralia's public sitemap, filter Q&A URLs by GLP-1 keywords in slugs | `candidates.jsonl` |
| 1b  | `scripts/02_discover_serper.py`  | Recall top-up via Serper.dev (Google search API) for questions where keywords appear only in body | `candidates_serper.jsonl` |
| 2   | `scripts/03_extract.py`          | Fetch each Q&A page (cached), parse question and physician answers | `extracted.jsonl` + `html_cache/` |
| 3   | `scripts/04_classify.py`         | Classify each Q&A using Claude API against codebook | `classified.jsonl` |
| 4   | `scripts/05_analyze.py`          | Aggregate classifications into frequency tables and crosstabs | `analysis_output/*.csv` |

The classification codebook (versioned) is in [`docs/codebook.md`](docs/codebook.md).

## Quick start

```bash
# 1. Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Discovery — sitemap (free, ~5 min)
python scripts/01_discover_sitemap.py --output data/candidates.jsonl

# 3. Discovery — recall top-up (Serper.dev, ~25 free queries)
export SERPER_API_KEY="..."
python scripts/02_discover_serper.py \
    --existing data/candidates.jsonl \
    --output data/candidates_serper.jsonl

# 4. Merge candidates
cat data/candidates.jsonl data/candidates_serper.jsonl | \
  python3 -c "
import sys, json
seen = set()
for line in sys.stdin:
    obj = json.loads(line)
    if obj['url'] not in seen:
        seen.add(obj['url'])
        print(line, end='')
" > data/candidates_merged.jsonl

# 5. Extraction (~20 min; cached & resumable)
python scripts/03_extract.py \
    --input data/candidates_merged.jsonl \
    --output data/extracted.jsonl \
    --cache-dir data/html_cache \
    --inspect    # remove --inspect after verifying selectors on first page

python scripts/03_extract.py \
    --input data/candidates_merged.jsonl \
    --output data/extracted.jsonl \
    --cache-dir data/html_cache

# 6. Classification (~30 min; ~$8 USD with Claude Sonnet)
export ANTHROPIC_API_KEY="..."
python scripts/04_classify.py \
    --input data/extracted.jsonl \
    --output data/classified.jsonl \
    --limit 5    # smoke test first

python scripts/04_classify.py \
    --input data/extracted.jsonl \
    --output data/classified.jsonl

# 7. Analysis
python scripts/05_analyze.py \
    --input data/classified.jsonl \
    --output-dir data/analysis_output
```

## Replication metadata

For a fully reproducible run, document these parameters in your manuscript's Methods section:

- **Date of collection**: e.g. April 2026
- **Sitemap snapshot**: `https://www.doctoralia.com.br/sitemap.xml` (lastmod values cached in `data/candidates.jsonl`)
- **Keyword list**: see header of `scripts/01_discover_sitemap.py` (`KEYWORDS` tuple)
- **Search API queries**: see `QUERIES` list in `scripts/02_discover_serper.py`
- **Classification model**: Claude Sonnet 4.5 (`claude-sonnet-4-5`), temperature 0
- **Codebook version**: see `docs/codebook.md` v1.0
- **Inter-rater validation**: 10% sample, two coders, Cohen's κ (see Methods §X)

## Data governance

The `data/` directory is `.gitignore`-d. **Do not commit raw or classified Q&A data to a public repository** — even though source data is publicly indexed, redistribution may concentrate identifiable information and trigger LGPD concerns. Share data through controlled channels (institutional repositories with access agreements, or upon reasonable request to the corresponding author with IRB/CEP approval reference).

The `data/` directory contains:
- `candidates*.jsonl` — URL discovery output
- `extracted.jsonl` — parsed Q&A content (contains physician names; a hashed version is the publishable artifact)
- `html_cache/` — raw HTML for re-parsing without re-fetching (large; not for distribution)
- `classified.jsonl` — LLM classifications
- `analysis_output/` — aggregate CSVs (publishable as supplementary material)

## Ethical and legal considerations

This study collects publicly indexed content. Key safeguards implemented in this pipeline:

1. **Robots.txt compliance**: `/perguntas-respostas/` is not disallowed; conservative crawl delay (2–4s, randomized) exceeds Bingbot's 1s baseline.
2. **Identifying User-Agent** with project contact email, per common research-crawler practice.
3. **Physician anonymization**: names are SHA-256 hashed in published artifacts (raw names retained only locally for QA).
4. **Patient anonymity**: questions are anonymous by platform design.
5. **No verbatim quotation in publication**: paraphrase only; even pseudonymous text can be re-identified via search.
6. **LGPD basis**: Art. 7 IX (legitimate interest) and Art. 11 II (c) (research with sensitive data, anonymized when possible). Art. 13 (special regime for public-health research).
7. **CEP/IRB approval**: required prior to publication; reference number to be inserted in Methods.

## Citation

If this pipeline is useful in your research, please cite the accompanying manuscript and methodologically reference Sehgal et al. (2026, Nature Health), whose Reddit-based GLP-1 study this work parallels and complements with Brazilian-language data.

## License

Code: MIT (see [LICENSE](LICENSE)). Data: not redistributed; see *Data governance*.
