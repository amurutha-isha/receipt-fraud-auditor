import base64
import json
import urllib.request
from typing import List, Optional
from pydantic import BaseModel, Field

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


class LineItem(BaseModel):
    name: str = Field(description="Item or service description")
    quantity: float = Field(default=1.0, description="Quantity purchased")
    unit_price: float = Field(description="Price per unit")
    total_price: float = Field(description="Total line price before or after item discount")


class ReceiptData(BaseModel):
    merchant_name: str = Field(description="Store, restaurant, or vendor name")
    date: Optional[str] = Field(default=None, description="Receipt date in YYYY-MM-DD format if visible")
    gstin: Optional[str] = Field(default=None, description="15-character Indian GSTIN if present, else null")
    currency: str = Field(default="INR", description="Currency symbol or code like INR or USD")
    items: List[LineItem] = Field(default_factory=list, description="All purchased line items")
    subtotal: float = Field(description="Subtotal before taxes")
    tax_amount: float = Field(default=0.0, description="Total tax (CGST + SGST + IGST or VAT)")
    grand_total: float = Field(description="Final payable bill total (Net Total / Total Incl. Tax)")


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_receipt_data(image_path: str, strict_retry: bool = False) -> ReceiptData:
    """
    Extract structured line items, taxes, and metadata from a receipt image
    using Ollama's native /api/chat endpoint with thinking disabled for fast GPU inference.
    """
    b64_img = _encode_image(image_path)

    prompt = (
        "Extract all receipt details accurately into the requested JSON schema. "
        "IMPORTANT: Set grand_total to the final payable bill total (Net Total / Total Incl. Tax), "
        "NOT the cash tendered or change returned. Read every line item price, tax, and GSTIN carefully."
    )
    if strict_retry:
        prompt += (
            " CRITICAL RETRY: A previous extraction failed math verification. "
            "Double-check every single digit on item prices, taxes, and grand total."
        )

    payload = {
        "model": "qwen3.5:4b",
        "stream": False,
        "think": False,
        "format": ReceiptData.model_json_schema(),
        "options": {"temperature": 0.0, "num_ctx": 4096},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_img],
            }
        ],
    }

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    raw_json = body["message"]["content"]
    return ReceiptData.model_validate_json(raw_json)