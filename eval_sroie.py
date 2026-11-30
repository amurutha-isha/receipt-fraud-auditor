import json
import re
import time
from pathlib import Path
from preprocess import enhance_receipt
from extractor import extract_receipt_data
from policy_auditor import audit_receipt

IMG_DIR = Path("datasets/archive (1)/SROIE2019/test/img")
ENT_DIR = Path("datasets/archive (1)/SROIE2019/test/entities")


def parse_amount(val: str) -> float:
    cleaned = re.sub(r"[^0-9.]", "", str(val))
    return float(cleaned) if cleaned else 0.0


def evaluate_sroie(sample_limit: int = 10):
    images = sorted(IMG_DIR.glob("*.jpg"))[:sample_limit]
    if not images:
        print(f"No images found in {IMG_DIR}. Check your extracted folder path.")
        return

    exact_total_matches = 0
    retry_recoveries = 0
    latencies = []

    print(f"\n--- Evaluating {len(images)} Real SROIE v2 Receipts on RTX 2050 ---\n")

    for img_path in images:
        gt_file = ENT_DIR / f"{img_path.stem}.txt"
        if not gt_file.exists():
            continue

        gt = json.loads(gt_file.read_text(encoding="utf-8", errors="ignore"))
        gt_total = parse_amount(gt.get("total", 0))

        t0 = time.perf_counter()
        clean_path = enhance_receipt(str(img_path))
        extracted = extract_receipt_data(clean_path, strict_retry=False)
        audit = audit_receipt(extracted)

        if not audit["math_passed"]:
            extracted = extract_receipt_data(clean_path, strict_retry=True)
            audit = audit_receipt(extracted)
            if abs(extracted.grand_total - gt_total) <= 0.5:
                retry_recoveries += 1

        dt = round(time.perf_counter() - t0, 2)
        latencies.append(dt)

        is_match = abs(extracted.grand_total - gt_total) <= 0.5
        exact_total_matches += int(is_match)
        status = "MATCH" if is_match else "MISS "
        print(
            f"[{status}] {img_path.name} | GT: {gt_total:.2f} | Pred: {extracted.grand_total:.2f} "
            f"| Verdict: {audit['verdict']} ({dt}s)"
        )

    total_acc = round((exact_total_matches / len(images)) * 100, 1)
    avg_lat = round(sum(latencies) / len(latencies), 2)
    print(f"\nSROIE Ground-Truth Total Extraction Accuracy: {exact_total_matches}/{len(images)} ({total_acc}%)")
    print(f"Self-Correction Retry Recoveries: {retry_recoveries} | Avg Latency: {avg_lat}s\n")


if __name__ == "__main__":
    evaluate_sroie(sample_limit=10)