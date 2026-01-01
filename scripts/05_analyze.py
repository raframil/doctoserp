"""
doctoralia_analyze.py

Aggregate classified Q&A records into summary statistics and export
CSVs ready to become figures and tables in the paper.

Outputs (in --output-dir):
  - question_types.csv          : frequency of question types
  - medications.csv             : frequency of medications mentioned
  - treatment_phases.csv        : distribution across treatment phases
  - urgency.csv                 : urgency level distribution
  - symptoms_by_category.csv    : symptom frequencies (questions vs answers)
  - symptoms_by_drug.csv        : cross-tab: symptom × medication
  - doctor_stances.csv          : distribution of doctor response stances
  - specialty_stance_crosstab.csv : specialty × stance (are endos more likely to qualify?)
  - demographics.csv            : demographic mentions
  - summary.txt                 : headline statistics for abstract/intro

Usage:
    python doctoralia_analyze.py \
        --input classified.jsonl \
        --output-dir analysis_output
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_classified(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            # Only keep successfully classified
            p3 = r.get("phase3", {})
            if p3.get("classification"):
                records.append(r)
    return records


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def counter_to_rows(c: Counter, total: int) -> list[list]:
    rows = []
    for key, count in c.most_common():
        pct = count / total * 100 if total else 0
        rows.append([key, count, f"{pct:.1f}%"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_output"))
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = load_classified(args.input)
    print(f"Loaded {len(records):,} classified records", file=sys.stderr)

    # ---- Aggregate question-level data ----
    q_types: Counter = Counter()
    meds: Counter = Counter()
    phases: Counter = Counter()
    urgencies: Counter = Counter()
    comorbidities: Counter = Counter()
    sex_counter: Counter = Counter()

    # Symptom data
    symptoms_in_q: Counter = Counter()
    symptoms_in_a: Counter = Counter()
    symptom_by_drug: dict[str, Counter] = defaultdict(Counter)
    meddra_soc_counter: Counter = Counter()

    # Answer-level
    stances: Counter = Counter()
    recommends_consult_total = 0
    total_answers = 0
    specialty_stance: dict[str, Counter] = defaultdict(Counter)

    # Cross-cuts
    type_by_phase: dict[str, Counter] = defaultdict(Counter)

    for rec in records:
        cls = rec["phase3"]["classification"]
        q = cls["question"]

        q_types[q.get("question_type") or "null"] += 1
        phases[q.get("treatment_phase") or "null"] += 1
        urgencies[q.get("urgency") or "null"] += 1

        for m in q.get("medications", []):
            meds[m] += 1

        demo = q.get("self_reported_demographics") or {}
        if demo.get("sex"):
            sex_counter[demo["sex"]] += 1
        for c in demo.get("comorbidities_mentioned") or []:
            comorbidities[c] += 1

        # Symptoms in question
        q_meds = q.get("medications", [])
        for sym in q.get("symptoms_mentioned") or []:
            cat = sym.get("symptom_category") or "other"
            symptoms_in_q[cat] += 1
            soc = sym.get("meddra_soc")
            if soc:
                meddra_soc_counter[soc] += 1
            # Attribute to drug(s) mentioned in the question
            for m in q_meds:
                symptom_by_drug[m][cat] += 1

        type_by_phase[q.get("treatment_phase") or "null"][q.get("question_type") or "null"] += 1

        # Answer-level aggregation
        for idx, ans in enumerate(cls.get("answers") or []):
            total_answers += 1
            stance = ans.get("doctor_stance") or "null"
            stances[stance] += 1
            if ans.get("recommends_consultation"):
                recommends_consult_total += 1

            # Specialty comes from Phase 2 extraction
            orig_answers = rec.get("answers") or []
            if idx < len(orig_answers):
                spec = orig_answers[idx].get("specialty") or "unknown"
                specialty_stance[spec][stance] += 1

            for sym in ans.get("symptoms_mentioned") or []:
                symptoms_in_a[sym.get("symptom_category") or "other"] += 1

    # ---- Write CSVs ----
    total = len(records)

    write_csv(
        args.output_dir / "question_types.csv",
        ["question_type", "count", "percentage"],
        counter_to_rows(q_types, total),
    )

    write_csv(
        args.output_dir / "medications.csv",
        ["medication", "count", "percentage"],
        counter_to_rows(meds, total),
    )

    write_csv(
        args.output_dir / "treatment_phases.csv",
        ["phase", "count", "percentage"],
        counter_to_rows(phases, total),
    )

    write_csv(
        args.output_dir / "urgency.csv",
        ["level", "count", "percentage"],
        counter_to_rows(urgencies, total),
    )

    # Symptoms — question vs. answer
    all_sym_categories = set(symptoms_in_q.keys()) | set(symptoms_in_a.keys())
    sym_rows = []
    for cat in sorted(all_sym_categories,
                      key=lambda c: -(symptoms_in_q[c] + symptoms_in_a[c])):
        sym_rows.append([cat, symptoms_in_q[cat], symptoms_in_a[cat]])
    write_csv(
        args.output_dir / "symptoms_by_category.csv",
        ["symptom_category", "mentions_in_questions", "mentions_in_answers"],
        sym_rows,
    )

    # Symptom × drug crosstab
    all_drugs = sorted(symptom_by_drug.keys())
    all_cats = sorted(
        {c for d in all_drugs for c in symptom_by_drug[d].keys()},
        key=lambda c: -sum(symptom_by_drug[d][c] for d in all_drugs),
    )
    rows = []
    for cat in all_cats:
        rows.append([cat] + [symptom_by_drug[d][cat] for d in all_drugs])
    write_csv(
        args.output_dir / "symptoms_by_drug.csv",
        ["symptom_category"] + all_drugs,
        rows,
    )

    write_csv(
        args.output_dir / "doctor_stances.csv",
        ["stance", "count", "percentage"],
        counter_to_rows(stances, total_answers),
    )

    # Specialty × stance
    all_stances = sorted(stances.keys())
    rows = []
    for spec in sorted(specialty_stance.keys(),
                       key=lambda s: -sum(specialty_stance[s].values())):
        total_for_spec = sum(specialty_stance[spec].values())
        rows.append([spec, total_for_spec] + [specialty_stance[spec][s] for s in all_stances])
    write_csv(
        args.output_dir / "specialty_stance_crosstab.csv",
        ["specialty", "total_answers"] + all_stances,
        rows,
    )

    # MedDRA SOC (for Nature Health-style table)
    write_csv(
        args.output_dir / "meddra_soc.csv",
        ["meddra_soc", "mentions", "percentage"],
        counter_to_rows(meddra_soc_counter, sum(meddra_soc_counter.values())),
    )

    # Demographics
    write_csv(
        args.output_dir / "demographics_sex.csv",
        ["sex", "count"],
        [[k, v] for k, v in sex_counter.most_common()],
    )
    write_csv(
        args.output_dir / "demographics_comorbidities.csv",
        ["comorbidity", "count"],
        [[k, v] for k, v in comorbidities.most_common()],
    )

    # Type × Phase crosstab — for understanding temporal concern patterns
    all_types = sorted({t for p in type_by_phase for t in type_by_phase[p]})
    rows = []
    for phase in sorted(type_by_phase.keys(),
                        key=lambda p: -sum(type_by_phase[p].values())):
        rows.append([phase] + [type_by_phase[phase][t] for t in all_types])
    write_csv(
        args.output_dir / "type_by_phase.csv",
        ["phase"] + all_types,
        rows,
    )

    # ---- Headline summary for abstract ----
    pct_consult = recommends_consult_total / max(total_answers, 1) * 100
    summary = f"""=== HEADLINE STATISTICS (Doctoralia GLP-1 Corpus) ===

Total Q&As classified:      {total:,}
Total doctor answers:       {total_answers:,}
Mean answers per question:  {total_answers / max(total, 1):.1f}

--- Question types ---
"""
    for qt, count in q_types.most_common(5):
        summary += f"  {qt:<25s} {count:>5} ({count/total*100:.1f}%)\n"

    summary += "\n--- Medications ---\n"
    for m, count in meds.most_common(5):
        summary += f"  {m:<25s} {count:>5} ({count/total*100:.1f}%)\n"

    summary += "\n--- Treatment phases ---\n"
    for p, count in phases.most_common():
        summary += f"  {p:<25s} {count:>5} ({count/total*100:.1f}%)\n"

    summary += "\n--- Top symptoms (questions) ---\n"
    for s, count in symptoms_in_q.most_common(10):
        summary += f"  {s:<25s} {count:>5}\n"

    summary += "\n--- Doctor stances ---\n"
    for st, count in stances.most_common():
        summary += f"  {st:<25s} {count:>5} ({count/max(total_answers,1)*100:.1f}%)\n"

    summary += f"\nAnswers recommending consultation: {recommends_consult_total}/{total_answers} ({pct_consult:.1f}%)\n"

    (args.output_dir / "summary.txt").write_text(summary, encoding="utf-8")

    print(summary, file=sys.stderr)
    print(f"\nAll outputs written to: {args.output_dir}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
