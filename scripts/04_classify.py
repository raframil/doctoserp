"""
doctoralia_classify.py

Phase 3: Classify extracted Q&A records using Claude API with structured JSON output.

For each record in extracted.jsonl:
  - Classifies the QUESTION (type, medications, treatment phase, urgency, demographics)
  - Classifies each ANSWER (doctor stance, recommends consultation, symptoms discussed)
  - Extracts symptoms/side effects from both sides with MedDRA categorization

Output: classified.jsonl with structured annotations appended to each record.

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."

    # Try on 5 records first
    python doctoralia_classify.py \
        --input extracted.jsonl \
        --output classified.jsonl \
        --limit 5

    # Full run (resumable)
    python doctoralia_classify.py \
        --input extracted.jsonl \
        --output classified.jsonl

Dependencies:
    pip install anthropic

Cost estimate:
    ~365 records × ~2k input tokens + ~1k output tokens
    At Sonnet pricing (~$3/M input, $15/M output):
        Input: 365 × 2000 / 1_000_000 × $3 = $2.19
        Output: 365 × 1000 / 1_000_000 × $15 = $5.48
    Total: ~$8 for full classification. Prompt caching reduces this by ~30%.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from anthropic import Anthropic, APIError
except ImportError:
    print("Run: pip install anthropic", file=sys.stderr)
    sys.exit(1)

CODEBOOK_VERSION = "1.0"
MODEL = "claude-sonnet-4-5"  # cheaper + faster than opus; switch to opus-4-7 for validation subset

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Você é um pesquisador em farmacovigilância digital e informática em saúde. Sua tarefa é classificar perguntas de pacientes e respostas de médicos sobre análogos de GLP-1 (semaglutida, tirzepatida, liraglutida, dulaglutida, etc.) segundo um codebook rigoroso.

PRINCÍPIOS OBRIGATÓRIOS:
1. Retorne APENAS JSON válido, sem markdown, sem explicações, sem blocos de código.
2. NUNCA infira informação que não está explícita no texto. Se dados demográficos não são mencionados, retorne null.
3. Use as categorias EXATAS do codebook abaixo. Não invente valores.
4. Uma pergunta pode ter MÚLTIPLOS sintomas mencionados — extraia todos.
5. O tipo de pergunta (question_type) é SINGLE-LABEL: escolha a categoria predominante.
6. Se o texto é muito curto ou ambíguo, use "unclear" / null livremente.

CODEBOOK — VALORES PERMITIDOS:

question_type (single): efficacy, side_effect, dosing, access_cost, interaction, switching, contraindication, compounded, administration, pregnancy_fertility, discontinuation, diagnosis_indication, other

medications (multi, lista): semaglutide, tirzepatide, liraglutide, dulaglutide, exenatide, lixisenatide, glp1_generic, other_drug
Mapeamento de marcas:
  - Ozempic/Wegovy/Rybelsus → semaglutide
  - Mounjaro/Zepbound → tirzepatide
  - Saxenda/Victoza → liraglutide
  - Trulicity → dulaglutide

treatment_phase (single): pre_initiation, initiation, titration, maintenance, deprescription, unclear

urgency (single): low, medium, high

doctor_stance (single, uma por resposta): confirms, refutes, qualifies, defers, redirects, informs_only

symptom_category (single, por sintoma): gastrointestinal, injection_site, psychiatric, reproductive_female, reproductive_male, endocrine_metabolic, thermoregulatory, musculoskeletal, hepatobiliary, cardiovascular, dermatologic, neurologic, general_fatigue, sensory, weight_related, other

temporal_pattern (single, por sintoma): acute, persistent, intermittent, unclear

attribution_certainty (single, por sintoma): certain, probable, possible, unclear

meddra_soc: use a System Organ Class oficial (ex: "Gastrointestinal disorders", "Nervous system disorders", "Psychiatric disorders", "Skin and subcutaneous tissue disorders", etc.). Em inglês.

meddra_pt: Preferred Term MedDRA em inglês se evidente (ex: "Nausea", "Vomiting", "Fatigue"). Null se ambíguo.
"""


SCHEMA_PROMPT = """Retorne um JSON com EXATAMENTE esta estrutura:

{
  "question": {
    "question_type": "...",
    "medications": ["..."],
    "treatment_phase": "...",
    "urgency": "...",
    "self_reported_demographics": {
      "age": null | int,
      "sex": null | "female" | "male" | "other",
      "comorbidities_mentioned": ["..."],
      "bmi_mentioned": null | number
    },
    "symptoms_mentioned": [
      {
        "raw_mention": "paráfrase curta do sintoma",
        "symptom_category": "...",
        "meddra_soc": "...",
        "meddra_pt": null | "...",
        "temporal_pattern": "...",
        "attribution_certainty": "..."
      }
    ],
    "notes": null | "justificativa se question_type=other"
  },
  "answers": [
    {
      "doctor_stance": "...",
      "recommends_consultation": true | false,
      "symptoms_mentioned": [ /* mesmo formato */ ],
      "notes": null | "..."
    }
  ]
}

IMPORTANTE:
- O array "answers" deve ter O MESMO NÚMERO de elementos que a lista de respostas fornecida, NA MESMA ORDEM.
- Se uma resposta é muito curta para classificar (< 20 chars), use doctor_stance="informs_only" e symptoms_mentioned=[].
- symptoms_mentioned pode ser [] se nenhum sintoma for discutido.
"""


def build_user_prompt(record: dict) -> str:
    """Build the classification prompt for a single Q&A record."""
    title = record.get("question_title") or ""
    body = record.get("question_body") or ""
    answers = record.get("answers", [])

    question_text = title
    if body and body != title:
        question_text = f"{title}\n\n{body}"

    answers_block = ""
    for i, a in enumerate(answers, 1):
        spec = a.get("specialty") or "especialidade não informada"
        text = a.get("answer_text") or "(resposta vazia)"
        answers_block += f"\n[Resposta {i} — {spec}]\n{text}\n"

    return f"""Classifique o seguinte par pergunta-respostas da plataforma Doctoralia.

=== PERGUNTA ===
{question_text}

=== RESPOSTAS ({len(answers)}) ===
{answers_block}

=== INSTRUÇÕES ===
{SCHEMA_PROMPT}

Retorne APENAS o objeto JSON, sem texto antes ou depois."""


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify_record(client: Anthropic, record: dict, max_retries: int = 3) -> dict | None:
    """Send record to Claude and parse the classification response."""
    prompt = build_user_prompt(record)

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=4000,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )

            raw = response.content[0].text.strip()

            # Strip markdown fences if model added them despite instructions
            if raw.startswith("```"):
                lines = raw.split("\n")
                raw = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
                raw = raw.strip()

            classification = json.loads(raw)

            # Validate structure
            if "question" not in classification or "answers" not in classification:
                raise ValueError("Missing 'question' or 'answers' keys")

            # Verify answer count matches
            expected = len(record.get("answers", []))
            actual = len(classification["answers"])
            if expected != actual:
                print(
                    f"    WARN: expected {expected} answers, got {actual}",
                    file=sys.stderr,
                )

            return {
                "classification": classification,
                "model": MODEL,
                "codebook_version": CODEBOOK_VERSION,
                "classified_at": datetime.now(timezone.utc).isoformat(),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }

        except json.JSONDecodeError as e:
            print(f"    JSON parse error (attempt {attempt+1}): {e}", file=sys.stderr)
            print(f"    Raw output: {raw[:300]}", file=sys.stderr)
            if attempt == max_retries - 1:
                return {
                    "classification": None,
                    "error": f"json_decode_error: {e}",
                    "raw_output": raw[:1000],
                    "codebook_version": CODEBOOK_VERSION,
                    "classified_at": datetime.now(timezone.utc).isoformat(),
                }

        except APIError as e:
            print(f"    API error (attempt {attempt+1}): {e}", file=sys.stderr)
            if attempt == max_retries - 1:
                return {
                    "classification": None,
                    "error": f"api_error: {e}",
                    "codebook_version": CODEBOOK_VERSION,
                    "classified_at": datetime.now(timezone.utc).isoformat(),
                }
            time.sleep(2 ** attempt)  # exponential backoff

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_already_classified(path: Path) -> set[str]:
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
    parser = argparse.ArgumentParser(description="Phase 3: Classify Q&As with Claude")
    parser.add_argument("--input", type=Path, required=True,
                        help="extracted.jsonl from Phase 2")
    parser.add_argument("--output", type=Path, default=Path("classified.jsonl"),
                        help="Output JSONL with classifications")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max records to classify (0 = no limit)")
    parser.add_argument("--model", default=MODEL,
                        help=f"Claude model (default: {MODEL})")
    args = parser.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: set ANTHROPIC_API_KEY environment variable.", file=sys.stderr)
        return 1

    global MODEL
    MODEL = args.model

    client = Anthropic()

    records = load_jsonl(args.input)
    print(f"Loaded {len(records):,} records from {args.input}", file=sys.stderr)

    done = load_already_classified(args.output)
    print(f"Already classified: {len(done):,}", file=sys.stderr)

    # Filter to records with actual content (skip HTTP errors from Phase 2)
    to_process = [
        r for r in records
        if r["url"] not in done
        and r.get("question_title")
        and r.get("answers")
    ]
    if args.limit:
        to_process = to_process[:args.limit]

    print(f"To classify: {len(to_process):,}", file=sys.stderr)
    print(f"Model: {MODEL}", file=sys.stderr)

    stats = {"ok": 0, "errors": 0, "total_input_tokens": 0, "total_output_tokens": 0}

    with args.output.open("a", encoding="utf-8") as out:
        for i, record in enumerate(to_process):
            url = record["url"]
            title = (record.get("question_title") or "")[:60]

            print(f"[{i+1}/{len(to_process)}] {title}", file=sys.stderr)

            result = classify_record(client, record)

            if result and result.get("classification"):
                stats["ok"] += 1
                stats["total_input_tokens"] += result.get("input_tokens", 0)
                stats["total_output_tokens"] += result.get("output_tokens", 0)
                q = result["classification"]["question"]
                print(
                    f"    OK: type={q.get('question_type')} "
                    f"phase={q.get('treatment_phase')} "
                    f"urgency={q.get('urgency')} "
                    f"symptoms={len(q.get('symptoms_mentioned', []))}",
                    file=sys.stderr,
                )
            else:
                stats["errors"] += 1
                print(f"    FAIL: {result.get('error') if result else 'no result'}",
                      file=sys.stderr)

            # Merge classification into original record
            output_record = dict(record)
            output_record["phase3"] = result or {"error": "classification_failed"}

            out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            out.flush()

    # Cost summary
    input_cost = stats["total_input_tokens"] / 1_000_000 * 3.0
    output_cost = stats["total_output_tokens"] / 1_000_000 * 15.0

    print(f"\n--- Summary ---", file=sys.stderr)
    print(f"Classified OK:   {stats['ok']}", file=sys.stderr)
    print(f"Errors:          {stats['errors']}", file=sys.stderr)
    print(f"Input tokens:    {stats['total_input_tokens']:,}", file=sys.stderr)
    print(f"Output tokens:   {stats['total_output_tokens']:,}", file=sys.stderr)
    print(f"Estimated cost:  ${input_cost + output_cost:.2f} USD", file=sys.stderr)
    print(f"Output:          {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
