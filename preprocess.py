import cv2
from pathlib import Path


def enhance_receipt(image_path: str, output_dir: str = "processed") -> str:
    """
    Enhance faded thermal receipts using grayscale conversion,
    CLAHE adaptive contrast, and downscaling for fast local VLM inference.
    """
    Path(output_dir).mkdir(exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Cap max dimension at 800px to reduce vision patch tokens and speed up RTX 2050 inference
    max_dim = 800
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Boost faded thermal ink without blowing out white backgrounds
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    out_path = str(Path(output_dir) / f"clean_{Path(image_path).name}")
    cv2.imwrite(out_path, enhanced)
    return out_path