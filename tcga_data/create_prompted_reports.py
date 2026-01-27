
import json

CLEANING_PROMPT = """You are a medical text extraction assistant. Extract only essential histopathological
findings from the diagnostic report below.

Instructions:
- Remove: Patient identifiers, measurement units, procedural details, non-diagnostic information
- Keep: Tumor type, differentiation grade, cellular features, invasion patterns, staging information
- Preserve: Original medical terminology
- Format: Single paragraph, concise

Report:
{report}

Extracted Findings:"""

def create_prompted_reports(
    input_jsonl='tcga_reports.jsonl',
    output_jsonl='tcga_reports_prompted.jsonl'
):
    print(f"Reading reports from {input_jsonl}...")

    reports = []
    with open(input_jsonl, 'r') as f:
        for line in f:
            reports.append(json.loads(line))

    print(f"Loaded {len(reports)} reports")
    print(f"\nExample original report (first 200 chars):")
    print(reports[0]['report'][:200] + "...")

    # Add prompt to each report
    prompted_reports = []
    for item in reports:
        prompted_item = {
            'pid': item['pid'],
            'report': CLEANING_PROMPT.format(report=item['report'])
        }
        prompted_reports.append(prompted_item)

    # Save
    with open(output_jsonl, 'w') as f:
        for item in prompted_reports:
            f.write(json.dumps(item) + '\n')

    print(f"\n✓ Saved {len(prompted_reports)} prompted reports to {output_jsonl}")
    print(f"\nExample prompted report (first 400 chars):")
    print(prompted_reports[0]['report'][:400] + "...")

    print("\nNext step:")
    print(f"  Run vLLM decoder with: {output_jsonl}")

if __name__ == "__main__":
    create_prompted_reports()


