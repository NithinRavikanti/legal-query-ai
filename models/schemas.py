from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Location(BaseModel):
    city: Optional[str] = None
    state: Optional[str] = None

class PoliceStation(BaseModel):
    id: Optional[str] = None
    name: Optional[str] = None
    address: Optional[str] = None
    location: Optional[Location] = None
    contact: Optional[str] = None
    area: Optional[str] = None
    emergencyNumber: Optional[str] = None

class Lawyer(BaseModel):
    id: Optional[str] = None
    name: Optional[str] = None
    specialization: Optional[List[str]] = None
    experienceYears: Optional[int] = None
    contact: Optional[str] = None
    email: Optional[str] = None
    location: Optional[Location] = None
    rating: Optional[float] = None
    barCouncilId: Optional[str] = None

class Analysis(BaseModel):
    intent: str
    emotion: str
    urgency_level: int
    keywords: List[str]
    requires_resources: bool

class LegalDocument(BaseModel):
    id: Optional[str] = None
    title: str
    content: str
    section: Optional[str] = None
    category: Optional[str] = None
    references: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

class ChatRequest(BaseModel):
    user_id: Optional[str] = None
    message: str
    session_id: Optional[str] = None
    location: Optional[Location] = None
    policeStations: Optional[List[PoliceStation]] = None
    lawyers: Optional[List[Lawyer]] = None

class ChatResponse(BaseModel):
    session_id: str
    response: str
    analysis: Analysis
    related_documents: List[LegalDocument]
    nearby_police_stations: List[PoliceStation]
    nearby_lawyers: List[Lawyer]
    action_steps: List[str]
    empathy_message: str

class IngestRequest(BaseModel):
    title: str
    content: str
    section: Optional[str] = None
    category: Optional[str] = None
    references: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

# Document analysis models
class AnalyzeResponse(BaseModel):
    bullets_en: str
    detailed_en: str
    detected_language: Optional[str] = None

class TranslateRequest(BaseModel):
    text: str
    target_lang: str

class TranslateResponse(BaseModel):
    text: str
    target_lang: str

class TTSRequest(BaseModel):
    text: str
    lang: str
