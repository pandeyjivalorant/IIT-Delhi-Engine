"""
Pramāṇa Engine — Updated CLI
==============================
Ab engine JSON ke saath CSV aur Excel bhi seedha le sakta hai!

Usage:
    pramana-engine --input data.json       # JSON (purana tarika)
    pramana-engine --input data.csv        # CSV (naya!)
    pramana-engine --input data.xlsx       # Excel (naya!)
    cat data.json | pramana-engine         # stdin se bhi
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime, timezone


# ── Format Converters ──────────────────────────────────────────────────────────

def csv_to_pramana(filepath: str) -> list[dict]:
    """CSV → Pramana Engine input format"""
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pandas chahiye CSV ke liye — run karo: pip install pandas")
        sys.exit(1)

    df = pd.read_csv(filepath)
    return _df_to_pramana(df)


def excel_to_pramana(filepath: str) -> list[dict]:
    """Excel (.xlsx) → Pramana Engine input format"""
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pandas chahiye Excel ke liye — run karo: pip install pandas openpyxl")
        sys.exit(1)

    df = pd.read_excel(filepath)
    return _df_to_pramana(df)


def _df_to_pramana(df) -> list[dict]:
    """
    DataFrame (CSV ya Excel) ko Pramana Engine format mein convert karta hai.

    Required columns (flexible naming):
        claim / statement / proposition
        source / author
        pramana_type / pramana / type
        confidence / score
        subject
        hetu
        sadhya
        example_subject

    Optional evidence columns:
        evidence_claim
        evidence_source
        evidence_pramana_type
        evidence_confidence
    """
    NOW = datetime.now(timezone.utc).isoformat()
    records = []

    PRAMANA_TYPES = ["Pratyakṣa", "Anumāna", "Upamāna", "Śabda", "Arthāpatti"]

    def get_col(row, *names, default=""):
        """Flexible column name matching"""
        for name in names:
            for col in df.columns:
                if col.strip().lower() == name.lower():
                    val = row.get(col, "")
                    if val and str(val).strip() not in ("nan", "None", ""):
                        return str(val).strip()
        return default

    def match_pramana(raw: str) -> str:
        raw = raw.lower()
        mapping = {
            "pratyaksa": "Pratyakṣa", "pratyaksha": "Pratyakṣa",
            "direct": "Pratyakṣa", "perception": "Pratyakṣa",
            "anumana": "Anumāna", "inference": "Anumāna",
            "upamana": "Upamāna", "analogy": "Upamāna",
            "sabda": "Śabda", "testimony": "Śabda", "verbal": "Śabda",
            "arthapatti": "Arthāpatti", "postulation": "Arthāpatti",
        }
        for key, val in mapping.items():
            if key in raw:
                return val
        return "Anumāna"

    for _, row in df.iterrows():
        row = row.to_dict()

        claim = get_col(row, "claim", "statement", "proposition", "text")
        if not claim:
            continue  # Khaali row skip

        source     = get_col(row, "source", "author", "observer", default="unknown")
        pramana_raw = get_col(row, "pramana_type", "pramana", "type", default="Anumāna")
        pramana_type = match_pramana(pramana_raw)

        try:
            confidence = float(get_col(row, "confidence", "score", default="0.75"))
            confidence = max(0.0, min(1.0, confidence))
        except ValueError:
            confidence = 0.75

        timestamp   = get_col(row, "timestamp", "date", default=NOW)
        subject     = get_col(row, "subject", default=claim.split()[0].lower())
        hetu        = get_col(row, "hetu", "reason", "cause", default="")
        sadhya      = get_col(row, "sadhya", "conclusion", "effect", default="")
        example_sub = get_col(row, "example_subject", "example", default="general")

        # Evidence columns (optional)
        evidence = []
        ev_claim = get_col(row, "evidence_claim", "evidence")
        if ev_claim:
            evidence.append({
                "claim": ev_claim,
                "source": get_col(row, "evidence_source", default=source),
                "pramana_type": match_pramana(
                    get_col(row, "evidence_pramana_type", default="Anumāna")
                ),
                "confidence": float(get_col(row, "evidence_confidence", default="0.70")),
                "timestamp": timestamp,
            })

        records.append({
            "proposition": {
                "claim": claim,
                "source": source,
                "pramana_type": pramana_type,
                "confidence": confidence,
                "timestamp": timestamp,
            },
            "evidence": evidence,
            "subject": subject,
            "hetu": hetu,
            "sadhya": sadhya,
            "example_subject": example_sub,
        })

    return records


def docx_to_pramana(filepath: str) -> list[dict]:
    """Word (.docx) table → Pramana Engine input format"""
    try:
        from docx import Document
    except ImportError:
        print("ERROR: python-docx chahiye — run karo: pip install python-docx")
        sys.exit(1)

    NOW = datetime.now(timezone.utc).isoformat()
    PRAMANA_MAP = {
        "pratyaksa": "Pratyakṣa", "pratyaksha": "Pratyakṣa", "direct": "Pratyakṣa",
        "anumana": "Anumāna",     "inference": "Anumāna",
        "upamana": "Upamāna",     "analogy": "Upamāna",
        "sabda": "Śabda",         "testimony": "Śabda",
        "arthapatti": "Arthāpatti","postulation": "Arthāpatti",
    }

    def fix_pramana(raw):
        for k, v in PRAMANA_MAP.items():
            if k in raw.lower(): return v
        return "Anumāna"

    doc     = Document(filepath)
    records = []

    for table in doc.tables:
        headers = [c.text.strip().lower().replace(" ", "_") for c in table.rows[0].cells]
        for row in table.rows[1:]:
            vals = [c.text.strip() for c in row.cells]
            if not any(vals): continue
            r     = dict(zip(headers, vals))
            claim = r.get("claim", "").strip()
            if not claim: continue

            try:    conf = max(0.0, min(1.0, float(r.get("confidence", "0.75"))))
            except: conf = 0.75
            try:    ev_conf = max(0.0, min(1.0, float(r.get("evidence_confidence", "0.70"))))
            except: ev_conf = 0.70

            evidence = []
            if r.get("evidence_claim"):
                evidence.append({
                    "claim":        r.get("evidence_claim", ""),
                    "source":       r.get("evidence_source", "unknown"),
                    "pramana_type": fix_pramana(r.get("evidence_pramana_type", "")),
                    "confidence":   ev_conf,
                    "timestamp":    NOW,
                })

            records.append({
                "proposition": {
                    "claim":        claim,
                    "source":       r.get("source", "unknown"),
                    "pramana_type": fix_pramana(r.get("pramana_type", "")),
                    "confidence":   conf,
                    "timestamp":    NOW,
                },
                "evidence":        evidence,
                "subject":         r.get("subject", claim.split()[0].lower()),
                "hetu":            r.get("hetu", ""),
                "sadhya":          r.get("sadhya", ""),
                "example_subject": r.get("example_subject", "general"),
            })

    return records


def load_input(source: str) -> list[dict]:
    """
    File extension ke hisaab se correct loader choose karta hai.
    JSON, CSV, Excel aur Word (.docx) — sab support karta hai.
    """
    if source == "-":
        return json.load(sys.stdin)

    path = Path(source)
    ext  = path.suffix.lower()

    if not path.exists():
        print(f"ERROR: File nahi mili: {source}")
        sys.exit(1)

    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]

    elif ext == ".csv":
        print(f"📄 CSV detected: {path.name}")
        return csv_to_pramana(str(path))

    elif ext in (".xlsx", ".xls"):
        print(f"📊 Excel detected: {path.name}")
        return excel_to_pramana(str(path))

    elif ext == ".docx":
        print(f"📝 Word detected: {path.name}")
        return docx_to_pramana(str(path))

    else:
        print(f"ERROR: Format support nahi hai: {ext}")
        print("Supported formats: .json  .csv  .xlsx  .docx")
        sys.exit(1)


# ── Main CLI ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pramāṇa Engine CLI — JSON, CSV, Excel teeno accept karta hai"
    )
    parser.add_argument(
        "--input", "-i", default="-",
        help="Input file: data.json | data.csv | data.xlsx  (default: stdin)"
    )
    parser.add_argument(
        "--out", "-o", default=None,
        help="Output JSON file (default: stdout)"
    )
    args = parser.parse_args()

    # ── Step 1: Load & convert input ──────────────────────────────────────────
    samples = load_input(args.input)
    print(f"✅ Loaded {len(samples)} samples")

    # ── Step 2: Run Pramana Engine on each sample ──────────────────────────────
    from pramana_engine.engine import PramanaEngine

    engine  = PramanaEngine()
    results = []

    for i, sample in enumerate(samples):
        try:
            out = engine.run(
                proposition_data = sample["proposition"],
                evidence_data    = sample.get("evidence", []),
                hetu             = sample.get("hetu", ""),
                sadhya           = sample.get("sadhya", ""),
                subject          = sample.get("subject", ""),
            )
            results.append({
                "sample_id":   i + 1,
                "claim":       sample["proposition"]["claim"],
                "verdict":     out.verdict.label.value,
                "elapsed_ms":  round(out.elapsed_time_ms, 2),
                "trace":       out.trace_json,
            })
            print(f"  [{i+1}/{len(samples)}] {out.verdict.label.value} — {sample['proposition']['claim'][:60]}...")

        except Exception as e:
            results.append({
                "sample_id": i + 1,
                "claim":     sample["proposition"].get("claim", ""),
                "verdict":   "error",
                "error":     str(e),
            })
            print(f"  [{i+1}/{len(samples)}] ❌ Error: {e}")

    # ── Step 3: Output results ─────────────────────────────────────────────────
    output_json = json.dumps(results, ensure_ascii=False, indent=2)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output_json)
        print(f"\n💾 Results saved: {args.out}")
    else:
        print("\n" + output_json)


if __name__ == "__main__":
    main()

    