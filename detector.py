import json
from pathlib import Path
from PIL import Image
import imagehash

DB_FILE = Path("claims_hashes.json")


def compute_hash(image_path: str) -> str:
    """Compute a 256-bit perceptual hash (phash) to avoid false positives on similar layouts."""
    with Image.open(image_path) as img:
        return str(imagehash.phash(img, hash_size=16))


def check_duplicate(image_path: str, threshold: int = 12) -> dict:
    """
    Compare incoming receipt against previously submitted receipts.
    256-bit Hamming distance <= 12 (>95.3% visual match) flags a duplicate.
    """
    new_hash_str = compute_hash(image_path)
    new_hash = imagehash.hex_to_hash(new_hash_str)

    history = json.loads(DB_FILE.read_text()) if DB_FILE.exists() else []

    for record in history:
        old_hash = imagehash.hex_to_hash(record["hash"])
        distance = new_hash - old_hash
        if distance <= threshold:
            similarity = round((1 - distance / 256) * 100, 1)
            return {
                "is_duplicate": True,
                "matched_claim_id": record["claim_id"],
                "similarity_pct": similarity,
                "hash": new_hash_str,
            }

    return {
        "is_duplicate": False,
        "matched_claim_id": None,
        "similarity_pct": 0.0,
        "hash": new_hash_str,
    }


def register_claim(claim_id: str, image_hash: str) -> None:
    """Persist approved/processed receipt hash to catch future duplicates."""
    history = json.loads(DB_FILE.read_text()) if DB_FILE.exists() else []
    history.append({"claim_id": claim_id, "hash": image_hash})
    DB_FILE.write_text(json.dumps(history, indent=2))