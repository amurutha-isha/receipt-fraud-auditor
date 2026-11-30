import time
from pathlib import Path
from PIL import Image, ImageDraw
from detector import check_duplicate, register_claim
from preprocess import enhance_receipt
from extractor import extract_receipt_data
from policy_auditor import audit_receipt

TEST_DIR = Path("benchmark_receipts")
TEST_DIR.mkdir(exist_ok=True)
DB_FILE = Path("claims_hashes.json")


def _generate_synthetic_receipt(filename: str, lines: list[str]) -> str:
    """Generate crisp synthetic receipt images so anyone cloning the repo can reproduce benchmarks."""
    img = Image.new("RGB", (520, 420), color=(248, 248, 245))
    draw = ImageDraw.Draw(img)
    y = 25
    for line in lines:
        draw.text((30, y), line, fill=(25, 25, 25))
        y += 32
    out = TEST_DIR / filename
    img.save(out)
    return str(out)


def build_test_suite() -> list[dict]:
    if DB_FILE.exists():
        DB_FILE.unlink()

    r1 = _generate_synthetic_receipt("01_clean_gst.png", [
        "SPICE GARDEN RESTAURANT",
        "GSTIN: 33AABCS1429B1ZB",
        "Date: 2026-11-28",
        "Paneer Tikka         1 x 450.00   450.00",
        "Butter Naan          4 x  80.00   320.00",
        "Subtotal: 770.00",
        "CGST + SGST (5%): 38.50",
        "Grand Total: 808.50"
    ])

    r2 = _generate_synthetic_receipt("02_policy_alcohol.png", [
        "METRO LOUNGE & DINING",
        "GSTIN: 33AABCS1429B1ZB",
        "Date: 2026-11-29",
        "Grilled Chicken      1 x 600.00   600.00",
        "Kingfisher Beer      2 x 250.00   500.00",
        "Subtotal: 1100.00",
        "Tax: 55.00",
        "Grand Total: 1155.00"
    ])

    r3 = _generate_synthetic_receipt("03_missing_gstin.png", [
        "APEX TECH SUPPLIES",
        "Date: 2026-11-30",
        "Ergonomic Chair      1 x 3200.00  3200.00",
        "Subtotal: 3200.00",
        "Tax: 0.00",
        "Grand Total: 3200.00"
    ])

    r4 = _generate_synthetic_receipt("04_tampered_total.png", [
        "CITY CAB SERVICES",
        "Date: 2026-11-30",
        "Airport Drop         1 x 850.00   850.00",
        "Toll Fee             1 x 150.00   150.00",
        "Subtotal: 1000.00",
        "Tax: 50.00",
        "Grand Total: 1450.00"
    ])

    return [
        {"path": r1, "expected": "APPROVED", "label": "Valid GST Dinner Claim"},
        {"path": r1, "expected": "DUPLICATE", "label": "Resubmitted Duplicate Claim"},
        {"path": r2, "expected": "REJECTED", "label": "Restricted Alcohol Policy Violation"},
        {"path": r3, "expected": "FLAGGED FOR REVIEW", "label": "High-Value (>2500) Missing GSTIN"},
        {"path": r4, "expected": "FLAGGED FOR REVIEW", "label": "Altered / Tampered Grand Total"},
    ]


def run_benchmark():
    cases = build_test_suite()
    passed = 0
    latencies = []

    print("\n--- Running Local Expense Fraud Auditor Benchmark ---\n")
    for idx, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        dup = check_duplicate(case["path"])
        if dup["is_duplicate"]:
            verdict = "DUPLICATE"
        else:
            clean = enhance_receipt(case["path"])
            data = extract_receipt_data(clean)
            audit = audit_receipt(data)
            if not audit["math_passed"]:
                data = extract_receipt_data(clean, strict_retry=True)
                audit = audit_receipt(data)
            verdict = audit["verdict"]
            register_claim(f"BENCH-{idx}", dup["hash"])

        dt = round(time.perf_counter() - t0, 2)
        latencies.append(dt)
        ok = verdict == case["expected"]
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['label']}: Got '{verdict}' (Expected '{case['expected']}') in {dt}s")

    avg_lat = round(sum(latencies) / len(latencies), 2)
    acc = round((passed / len(cases)) * 100, 1)
    print(f"\nSummary: {passed}/{len(cases)} Passed ({acc}%) | Avg Latency on RTX 2050: {avg_lat}s\n")


if __name__ == "__main__":
    run_benchmark()