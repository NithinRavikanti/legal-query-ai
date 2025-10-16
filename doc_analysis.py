import io
import logging
from typing import Optional, Tuple

from pypdf import PdfReader

try:
    import docx  # python-docx
except Exception:  # pragma: no cover
    docx = None

try:
    from langdetect import detect as lang_detect
except Exception:  # pragma: no cover
    lang_detect = None

try:
    from gtts import gTTS
except Exception:  # pragma: no cover
    gTTS = None

try:
    # Optional OCR stack (requires system deps like poppler and tesseract)
    from pdf2image import convert_from_bytes  # type: ignore
    import pytesseract  # type: ignore
    OCR_AVAILABLE = True
except Exception:  # pragma: no cover
    OCR_AVAILABLE = False

from utils.llm_provider import LLMProvider

logger = logging.getLogger("doc-analysis")

SUPPORTED_LANGS = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam"}


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    text_parts = []
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            if t:
                text_parts.append(t)
    except Exception as e:
        logger.warning(f"PDF text extraction failed: {e}")
    text = "\n".join(text_parts).strip()

    if len(text) < 200 and OCR_AVAILABLE:
        try:
            images = convert_from_bytes(pdf_bytes)
            ocr_texts = []
            for img in images:
                ocr_texts.append(pytesseract.image_to_string(img))
            text = "\n".join(ocr_texts).strip()
            logger.info("OCR extraction completed for scanned PDF")
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
    return text


def extract_text_from_docx(docx_bytes: bytes) -> str:
    if not docx:
        raise RuntimeError("python-docx not installed")
    doc = docx.Document(io.BytesIO(docx_bytes))
    return "\n".join([p.text for p in doc.paragraphs]).strip()


def detect_language(text: str) -> Optional[str]:
    if not text:
        return None
    if lang_detect is None:
        return None
    try:
        return lang_detect(text)
    except Exception:
        return None


async def summarize_text(text: str, provider: Optional[LLMProvider] = None) -> Tuple[str, str]:
    provider = provider or LLMProvider()
    base_prompt = (
        "You are a legal document assistant. Summarize the following document clearly and accurately. "
        "Avoid fabrications. Focus on key facts, sections, parties, dates, obligations, and outcomes.\n\n"
        f"Document:\n{text[:10000]}\n\n"  # trim very long inputs
    )
    bullets_prompt = (
        base_prompt
        + "Produce 5 concise bullet points using '-' as bullet markers. Keep each bullet under 20 words."
    )
    detailed_prompt = (
        base_prompt
        + "Produce a detailed multi-paragraph summary (2-4 paragraphs). Use plain language and be specific."
    )

    bullets = await provider.generate(bullets_prompt, temperature=0.2, max_tokens=512)
    detailed = await provider.generate(detailed_prompt, temperature=0.2, max_tokens=768)
    return bullets.strip(), detailed.strip()


async def translate_text(text: str, target_lang: str, provider: Optional[LLMProvider] = None) -> str:
    provider = provider or LLMProvider()
    lang_name = SUPPORTED_LANGS.get(target_lang.lower(), target_lang)
    prompt = (
        f"Translate the following text into {lang_name}. Keep meaning accurate, legal terms precise, and formatting.\n\nText:\n{text}"
    )
    translated = await provider.generate(prompt, temperature=0.1, max_tokens=2048)
    return translated.strip()


def tts_gtts(text: str, lang: str) -> bytes:
    if gTTS is None:
        raise RuntimeError("gTTS not installed")
    # gTTS expects BCP-47 like 'en', 'hi', 'ta', 'te', 'kn', 'ml' which it supports.
    buf = io.BytesIO()
    try:
        tts = gTTS(text=text, lang=lang)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        raise RuntimeError(f"TTS generation failed: {e}")
