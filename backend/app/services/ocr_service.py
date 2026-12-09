"""OCR via Tesseract (pytesseract). Degrades gracefully when the Tesseract binary is not installed."""
import io
import logging
import os
import shutil
from functools import lru_cache

logger = logging.getLogger(__name__)

_WIN_DEFAULTS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


@lru_cache
def tesseract_path() -> str | None:
    env = os.environ.get("TESSERACT_CMD")
    if env and os.path.exists(env):
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for p in _WIN_DEFAULTS:
        if os.path.exists(p):
            return p
    return None


def ocr_available() -> bool:
    return tesseract_path() is not None


def ocr_status() -> dict:
    path = tesseract_path()
    version = None
    if path:
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = path
            version = str(pytesseract.get_tesseract_version())
        except Exception as exc:  # pragma: no cover
            logger.warning("Tesseract found but unusable: %s", exc)
            path = None
    return {"available": path is not None, "path": path, "version": version}


def ocr_image_bytes(data: bytes, lang: str = "eng") -> str:
    """Run Tesseract on raw image bytes. Raises RuntimeError if Tesseract is unavailable."""
    path = tesseract_path()
    if not path:
        raise RuntimeError(
            "Tesseract OCR is not installed. Install it (https://github.com/UB-Mannheim/tesseract/wiki) "
            "or set TESSERACT_CMD to enable OCR for scanned documents."
        )
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = path
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("L")  # greyscale improves recognition
        return pytesseract.image_to_string(img, lang=lang)
