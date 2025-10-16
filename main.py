import asyncio
import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from typing import List, Optional
from config import settings
from models.schemas import (
    ChatRequest,
    ChatResponse,
    IngestRequest,
    LegalDocument,
    Analysis,
    AnalyzeResponse,
    TranslateRequest,
    TranslateResponse,
    TTSRequest,
    PoliceStation,
    Lawyer,
)
from utils.llm_provider import LLMProvider
from orchestrator import Orchestrator
from pypdf import PdfReader
from doc_analysis import (
    extract_text_from_pdf,
    extract_text_from_docx,
    detect_language,
    summarize_text,
    translate_text,
    tts_gtts,
)
from utils.resources_provider import ResourcesProvider

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ai-service")

app = FastAPI(title="Legal AI Multi-Agent Service", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orch = Orchestrator()
resources = ResourcesProvider()


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/ai/config")
async def config():
    return {
        "llm_mode": settings.LLM_MODE,
        "ollama_model": settings.OLLAMA_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chroma_db_dir": settings.CHROMA_DB_DIR,
    }


@app.get("/api/ai/ollama-status")
async def ollama_status():
    provider = LLMProvider()
    status = await provider.check_server_status()

    return {
        "ollama_base_url": settings.OLLAMA_BASE_URL,
        "ollama_model": settings.OLLAMA_MODEL,
        **status,
    }


async def _enrich_resources_if_needed(
    analysis: Analysis,
    req_location: Optional[dict],
    req_police: Optional[List[dict]],
    req_lawyers: Optional[List[dict]],
):
    police = list(req_police or [])
    lawyers = list(req_lawyers or [])
    location_out = req_location or None

    if analysis.requires_resources and (not police or not lawyers):
        city = (req_location or {}).get("city") if req_location else None
        state = (req_location or {}).get("state") if req_location else None
        try:
            if city or state:
                logger.info(f"Fetching resources for location city={city}, state={state}")
                loc, pol, law = await resources.find_resources_for_location(city, state, limit=settings.RESOURCE_LIMIT)
                if loc:
                    location_out = {"city": loc.get("city"), "state": loc.get("state")}
                if pol:
                    police.extend(pol)
                if law:
                    lawyers.extend(law)
            else:
                logger.info("No location provided; skipping resource lookup")
        except Exception as e:
            logger.warning(f"Resource lookup failed: {e}")

    return location_out, police[: settings.RESOURCE_LIMIT], lawyers[: settings.RESOURCE_LIMIT]


@app.post("/api/ai/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message:
        raise HTTPException(status_code=400, detail="message is required")

    session_id = req.session_id or orch.new_session()
    analysis_dict = orch.analyze(req.message)
    analysis = Analysis(**analysis_dict)
    contexts = orch.retrieve(req.message, k=5)

    req_location = req.location.model_dump() if req.location else None
    req_police = [p.model_dump() for p in (req.policeStations or [])]
    req_lawyers = [l.model_dump() for l in (req.lawyers or [])]

    location_used, police_used, lawyers_used = await _enrich_resources_if_needed(
        analysis=analysis,
        req_location=req_location,
        req_police=req_police,
        req_lawyers=req_lawyers,
    )

    resp_text = await orch.respond(
        message=req.message,
        analysis=analysis_dict,
        contexts=contexts,
        location=location_used,
        police=police_used,
        lawyers=lawyers_used,
    )

    # Build action steps
    if analysis.intent == "emergency":
        action_steps = [
            "Move to a safe location.",
            "Call the emergency number 112 or your nearest police station.",
            "Document incidents with dates, times, and details.",
            "Reach out to a trusted person.",
        ]
    elif analysis.requires_resources and not req_location:
        action_steps = [
            "Share your PIN code or city/state to fetch nearby police stations and lawyers.",
            "If in immediate danger, dial 112 (pan-India emergency).",
        ]
    else:
        action_steps = [
            "Review the referenced legal sections.",
            "Collect any evidence and keep records organized.",
            "Consult a qualified lawyer if needed.",
        ]

    empathy_message = (
        "I understand this may be difficult. You are not alone and help is available."
        if analysis.intent != "legal_info"
        else ""
    )

    related_docs: List[LegalDocument] = []
    for c in contexts:
        related_docs.append(
            LegalDocument(
                id=c.get("id"),
                title=(c.get("metadata", {}) or {}).get("title", ""),
                content=c.get("content", ""),
                section=(c.get("metadata", {}) or {}).get("section"),
                category=(c.get("metadata", {}) or {}).get("category"),
                references=None,
                metadata=c.get("metadata", {}),
            )
        )

    # Coerce to typed models for response
    police_models = []
    for p in police_used:
        try:
            police_models.append(PoliceStation(**p))
        except Exception:
            # Already a model
            police_models.append(p)

    lawyer_models = []
    for l in lawyers_used:
        try:
            lawyer_models.append(Lawyer(**l))
        except Exception:
            lawyer_models.append(l)

    return ChatResponse(
        session_id=session_id,
        response=resp_text,
        analysis=analysis,
        related_documents=related_docs,
        nearby_police_stations=police_models,
        nearby_lawyers=lawyer_models,
        action_steps=action_steps,
        empathy_message=empathy_message,
    )


@app.post("/api/ai/ingest-document")
async def ingest_document(req: IngestRequest):
    meta = {"section": req.section, "category": req.category, "references": req.references}
    result = orch.ingest(title=req.title, content=req.content, metadata=meta)
    return {"status": "ok", **result}


@app.post("/api/ai/ingest-pdf")
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    data = await file.read()
    try:
        with open(f"/tmp/{file.filename}", "wb") as f:
            f.write(data)
        reader = PdfReader(f"/tmp/{file.filename}")
        text = "\n".join([p.extract_text() or "" for p in reader.pages])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        try:
            os.remove(f"/tmp/{file.filename}")
        except Exception:
            pass
    result = orch.ingest(title=file.filename, content=text, metadata={"source": "pdf"})
    return {"status": "ok", **result}


# -------- Document Analysis Endpoints --------
@app.post("/api/ai/document/analyze", response_model=AnalyzeResponse)
async def analyze_document(file: UploadFile = File(...)):
    name = file.filename.lower()
    data = await file.read()
    text = ""
    if name.endswith(".pdf"):
        text = extract_text_from_pdf(data)
    elif name.endswith(".docx") or name.endswith(".doc"):
        try:
            text = extract_text_from_docx(data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"DOCX extraction failed: {e}")
    else:
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported")

    if not text or len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Unable to extract text from document. If it's scanned, ensure OCR dependencies are installed.")

    detected = detect_language(text) or "en"
    bullets, detailed = await summarize_text(text)
    return AnalyzeResponse(bullets_en=bullets, detailed_en=detailed, detected_language=detected)


@app.post("/api/ai/document/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    if not req.text or not req.target_lang:
        raise HTTPException(status_code=400, detail="text and target_lang are required")
    translated = await translate_text(req.text, req.target_lang)
    return TranslateResponse(text=translated, target_lang=req.target_lang)


@app.post("/api/ai/document/tts")
async def tts(req: TTSRequest):
    if not req.text or not req.lang:
        raise HTTPException(status_code=400, detail="text and lang are required")
    try:
        audio = tts_gtts(req.text, req.lang)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=settings.SERVICE_PORT, reload=False)