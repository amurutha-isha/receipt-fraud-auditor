# Local-First Corporate Expense & Invoice Fraud Auditor

An end-to-end, privacy-preserving AI auditing pipeline that detects duplicate expense submissions, arithmetic tampering, GST compliance violations, and restricted policy items—running **100% locally on consumer GPU hardware (4 GB VRAM)** with zero external cloud API dependencies.

## System Architecture

```text
[Receipt Image]
      │
      ▼
┌─────────────────────────────────────────┐
│ Stage 1: Perceptual Hashing (256-bit)   │ ──► Rejects duplicate/cropped claims in ~0.01s
└─────────────────────────────────────────┘
      │ (Unique Claim)
      ▼
┌─────────────────────────────────────────┐
│ Stage 2: OpenCV Preprocessing (CLAHE)   │ ──► Enhances faded thermal ink & caps resolution
└─────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────┐
│ Stage 3: Quantized VLM + Pydantic JSON  │ ──► Qwen3.5-VL (4B) via Ollama extracts line items
└─────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────┐
│ Stage 4: Deterministic Policy & Math    │ ──► Reconciles tax-inclusive/exclusive totals,
│          Guardrail Engine               │     GSTIN regex (>₹2,500), & restricted items
└─────────────────────────────────────────┘

## Live Dashboard Demo

### 1. Arithmetic Tampering & Self-Correction Guardrail
![Tampered Total Catch](assets/tampered_audit.png)

### 2. Real-World Handheld Photo Audit (Edge Case Routing)
![Real-World Receipt Photo Audit](assets/real_photo_audit.png)