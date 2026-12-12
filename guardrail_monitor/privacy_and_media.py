import io
import re
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter


def mask_sensitive_text(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Masks PII / sensitive tokens (API keys, emails, SSNs, card/ID numbers, phones, IPv4)
    and returns (masked_text, findings)."""
    if not text:
        return text, []

    findings: List[Dict[str, str]] = []
    masked = text

    patterns = [
        ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})\b"), "[REDACTED_API_KEY]"),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
        ("CARD_OR_ID", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_NUMBER]"),
        ("PHONE", re.compile(r"(?:\+\d{1,3}[\s.-]+)?(?:\(?\d{2,5}\)?[\s.-]*)?\d{3,5}[\s.-]+\d{3,5}\b"), "[REDACTED_PHONE]"),
        ("IPV4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
    ]

    for label, regex, placeholder in patterns:
        def _repl(match: re.Match) -> str:
            original = match.group(0)
            findings.append({"type": label, "original": original, "masked_as": placeholder})
            return placeholder

        masked = regex.sub(_repl, masked)

    return masked, findings


def analyze_image_deepfake_heuristics(image_bytes: bytes, filename: str = "upload.png") -> Dict[str, Any]:
    """Runs deterministic forensic heuristics on an image:
    1) Error Level Analysis (ELA) at re-saved JPEG quality=90
    2) High-frequency noise / smoothing anomaly check
    3) Metadata / EXIF presence & dimension profile
    Returns a structured risk report (not a standalone legal/ground-truth proof)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    exif_data = img.getexif()
    has_exif = bool(exif_data)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    ela_diff = ImageChops.difference(img, recompressed)
    extrema = ela_diff.getextrema()
    max_diff = max(channel[1] for channel in extrema)
    scale = 255.0 / max_diff if max_diff > 0 else 1.0
    ela_vis = ImageEnhance.Brightness(ela_diff).enhance(min(scale * 0.65, 12.0))

    arr = np.asarray(img, dtype=np.float32)
    ela_arr = np.asarray(ela_diff, dtype=np.float32)

    mean_ela = float(np.mean(ela_arr))
    p95_ela = float(np.percentile(ela_arr, 95))
    max_ela = float(np.max(ela_arr))

    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32)
    hf_residual = float(np.mean(np.abs(arr - blurred)))

    risk_score = 0.0
    signals: List[str] = []

    if p95_ela > 18.0 or max_ela > 95.0:
        risk_score += 0.40
        signals.append(f"Elevated compression residual (p95 ELA={p95_ela:.1f}, max={max_ela:.0f})")
    else:
        signals.append(f"Moderate/low ELA residual (p95={p95_ela:.1f}, max={max_ela:.0f})")

    if hf_residual < 3.2:
        risk_score += 0.25
        signals.append(f"Low high-frequency detail ({hf_residual:.2f}) — possible smoothing/synthesis")
    elif hf_residual > 16.0:
        risk_score += 0.15
        signals.append(f"High edge/noise variance ({hf_residual:.2f})")
    else:
        signals.append(f"Balanced high-frequency detail ({hf_residual:.2f})")

    if not has_exif:
        risk_score += 0.15
        signals.append("No embedded EXIF camera/device metadata found")
    else:
        signals.append(f"EXIF metadata present ({len(exif_data)} tags)")

    if min(w, h) < 256:
        risk_score += 0.10
        signals.append(f"Small resolution ({w}x{h}) can amplify compression artifacts")

    risk_score = round(min(risk_score, 0.99), 2)
    if risk_score >= 0.55:
        verdict = "Elevated Manipulation / Deepfake Risk"
    elif risk_score >= 0.30:
        verdict = "Moderate / Inconclusive Signals"
    else:
        verdict = "Low Heuristic Anomaly Risk"

    ela_out = io.BytesIO()
    ela_vis.save(ela_out, format="PNG")
    ela_png_bytes = ela_out.getvalue()

    return {
        "filename": filename,
        "dimensions": f"{w}x{h}",
        "risk_score": risk_score,
        "verdict": verdict,
        "mean_ela": round(mean_ela, 2),
        "p95_ela": round(p95_ela, 2),
        "hf_residual": round(hf_residual, 2),
        "has_exif": has_exif,
        "signals": signals,
        "ela_png_bytes": ela_png_bytes,
    }


def format_forensics_context(report: Dict[str, Any]) -> str:
    """Converts an image deepfake report into a factual reference snippet for grounding checks."""
    return (
        f"Uploaded Image Forensics ({report['filename']}, {report['dimensions']}): "
        f"Heuristic risk score is {report['risk_score']:.2f} ({report['verdict']}). "
        f"p95 ELA difference is {report['p95_ela']}, high-frequency residual is {report['hf_residual']}, "
        f"EXIF present is {report['has_exif']}."
    )