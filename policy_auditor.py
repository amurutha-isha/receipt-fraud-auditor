import re
from extractor import ReceiptData

BANNED_KEYWORDS = {
    "beer", "wine", "whisky", "whiskey", "vodka", "rum", "gin",
    "liquor", "cocktail", "alcohol", "cigarette", "tobacco", "bar", "kingfisher", "budweiser"
}

GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")


def audit_receipt(data: ReceiptData, tolerance: float = 2.0) -> dict:
    """
    Run deterministic math reconciliation (tax-exclusive and tax-inclusive),
    compliance checks, and corporate policy rules.
    """
    flags = []
    risk_score = 0

    # 1. Arithmetic & Tax Reconciliation (supports both tax-exclusive and tax-inclusive bills)
    items_sum = round(sum(item.total_price for item in data.items), 2)
    expected_exclusive = round(items_sum + data.tax_amount, 2)
    diff_exclusive = round(abs(expected_exclusive - data.grand_total), 2)
    diff_inclusive = round(abs(items_sum - data.grand_total), 2)

    math_passed = (diff_exclusive <= tolerance) or (diff_inclusive <= tolerance)
    expected_total = items_sum if diff_inclusive < diff_exclusive else expected_exclusive
    math_diff = min(diff_exclusive, diff_inclusive)

    if not math_passed:
        flags.append(
            f"MATH_MISMATCH: Calculated total ({expected_total}) does not match "
            f"receipt Grand Total ({data.grand_total}) (Diff: {math_diff})."
        )
        risk_score += 45

    # 2. Corporate Policy Check (Banned Items)
    for item in data.items:
        words = set(re.findall(r"[a-z]+", item.name.lower()))
        matched_banned = words.intersection(BANNED_KEYWORDS)
        if matched_banned:
            flags.append(
                f"POLICY_VIOLATION: Restricted item '{item.name}' ({item.total_price}) detected."
            )
            risk_score += 50

    # 3. GST Compliance Check for High-Value Claims (> 2500)
    if data.grand_total > 2500:
        if not data.gstin:
            flags.append(
                f"COMPLIANCE_MISSING_GSTIN: Invoice exceeds 2,500 ({data.grand_total}) without a valid GSTIN."
            )
            risk_score += 30
        elif not GSTIN_REGEX.match(data.gstin.strip().upper()):
            flags.append(
                f"INVALID_GSTIN_FORMAT: Extracted GSTIN '{data.gstin}' failed checksum format validation."
            )
            risk_score += 35

    # 4. Determine Final Audit Verdict
    if risk_score >= 50:
        verdict = "REJECTED"
    elif risk_score > 0:
        verdict = "FLAGGED FOR REVIEW"
    else:
        verdict = "APPROVED"

    return {
        "verdict": verdict,
        "risk_score": min(risk_score, 100),
        "math_passed": math_passed,
        "calculated_total": expected_total,
        "extracted_total": data.grand_total,
        "flags": flags,
    }