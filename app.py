import time
import uuid
from pathlib import Path
import pandas as pd
import streamlit as st

from detector import check_duplicate, register_claim
from preprocess import enhance_receipt
from extractor import extract_receipt_data
from policy_auditor import audit_receipt

st.set_page_config(page_title="Expense & Invoice Fraud Auditor", layout="wide")
st.title("Local-First Expense & Invoice Fraud Auditor")
st.caption("Powered by Quantized Qwen3.5-VL (Ollama) + OpenCV + Perceptual Hashing + Deterministic Guardrails")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

with st.sidebar:
    st.header("Audit Controls")
    skip_dup_register = st.checkbox("Dry-run mode (do not save hash to history)", value=False)
    if st.button("Reset Duplicate History"):
        db_file = Path("claims_hashes.json")
        if db_file.exists():
            db_file.unlink()
        st.success("Duplicate claim history cleared.")

uploaded_file = st.file_uploader("Upload a receipt or GST invoice (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    claim_id = f"CLM-{uuid.uuid4().hex[:6].upper()}"
    raw_path = UPLOAD_DIR / f"{claim_id}_{uploaded_file.name}"
    raw_path.write_bytes(uploaded_file.getbuffer())

    col_img, col_res = st.columns([1, 1.4])

    with col_img:
        st.subheader("Submitted Document")
        st.image(str(raw_path), use_container_width=True)

    with col_res:
        st.subheader(f"Audit Report — {claim_id}")
        start_time = time.perf_counter()

        # Stage 1: Perceptual Hash Duplicate Detection
        dup_result = check_duplicate(str(raw_path))
        if dup_result["is_duplicate"]:
            st.error(
                f"**REJECTED — DUPLICATE CLAIM DETECTED**\n\n"
                f"Matches **{dup_result['matched_claim_id']}** with "
                f"**{dup_result['similarity_pct']}%** visual similarity."
            )
            st.stop()

        # Stage 2: OpenCV Preprocessing
        with st.spinner("Enhancing thermal contrast & running local Qwen3.5-VL extraction..."):
            clean_path = enhance_receipt(str(raw_path))

            # Stage 3 & 4: Extraction + Self-Correcting Math Retry Loop
            extracted = extract_receipt_data(clean_path, strict_retry=False)
            audit = audit_receipt(extracted)
            retried = False

            if not audit["math_passed"]:
                retried = True
                extracted = extract_receipt_data(clean_path, strict_retry=True)
                audit = audit_receipt(extracted)

        elapsed = round(time.perf_counter() - start_time, 2)

        # Verdict Banner
        verdict = audit["verdict"]
        if verdict == "APPROVED":
            st.success(f"**VERDICT: {verdict}** | Risk Score: {audit['risk_score']}/100 | Time: {elapsed}s")
        elif verdict == "FLAGGED FOR REVIEW":
            st.warning(f"**VERDICT: {verdict}** | Risk Score: {audit['risk_score']}/100 | Time: {elapsed}s")
        else:
            st.error(f"**VERDICT: {verdict}** | Risk Score: {audit['risk_score']}/100 | Time: {elapsed}s")

        if retried:
            st.info("Self-Correction Triggered: Initial pass failed arithmetic check; re-verified with strict digit audit.")

        # Audit Flags
        if audit["flags"]:
            st.markdown("### Audit Findings")
            for flag in audit["flags"]:
                st.write(f"- {flag}")
        else:
            st.write("All arithmetic, GSTIN, and corporate policy checks passed.")

        # Structured Metadata
        m1, m2, m3 = st.columns(3)
        m1.metric("Merchant", extracted.merchant_name)
        m2.metric("Extracted Total", f"{extracted.currency} {extracted.grand_total}")
        m3.metric("Calculated Total", f"{extracted.currency} {audit['calculated_total']}")

        st.write(f"**Date:** {extracted.date or 'Not detected'} | **GSTIN:** {extracted.gstin or 'None'}")

        # Line Items Table
        if extracted.items:
            st.markdown("### Extracted Line Items")
            df = pd.DataFrame([item.model_dump() for item in extracted.items])
            st.dataframe(df, use_container_width=True, hide_index=True)

        if not skip_dup_register:
            register_claim(claim_id, dup_result["hash"])