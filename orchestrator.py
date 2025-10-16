import uuid
from typing import Dict, Any, List
from agents.intent_classification_agent import IntentClassificationAgent
from agents.emotion_detection_agent import EmotionDetectionAgent
from agents.rag_agent import RAGAgent
from agents.response_generator_agent import ResponseGeneratorAgent
from utils.llm_provider import LLMProvider
from config import settings


class Orchestrator:
    def __init__(self):
        self.intent_agent = IntentClassificationAgent()
        self.emotion_agent = EmotionDetectionAgent()
        self.rag_agent = RAGAgent(db_dir=settings.CHROMA_DB_DIR, embedding_model=settings.EMBEDDING_MODEL)
        self.response_agent = ResponseGeneratorAgent(LLMProvider())

    def analyze(self, message: str) -> Dict[str, Any]:
        intent = self.intent_agent.classify(message)
        emo = self.emotion_agent.detect(message)
        keywords = []
        for kw in [
            "harassment",
            "threat",
            "assault",
            "ipc",
            "section",
            "fraud",
            "cyber",
            "stalking",
            "rape",
            "kidnap",
            "violence",
            "police",
            "lawyer",
            "fir",
            "complaint",
            "help",
        ]:
            if kw in message.lower():
                keywords.append(kw)

        # Determine if we should fetch real-world resources
        if intent["intent"] == "legal_info":
            requires_resources = False
        else:
            situational_triggers = {"police", "fir", "assault", "stalking", "threat", "harassment", "violence", "rape", "kidnap", "help", "lawyer"}
            requires_resources = any(k in situational_triggers for k in keywords)

        analysis = {
            "intent": intent["intent"],
            "emotion": emo["emotion"],
            "urgency_level": emo["urgency_level"],
            "keywords": keywords,
            "requires_resources": requires_resources,
        }
        return analysis

    def retrieve(self, message: str, k: int = 5) -> List[Dict[str, Any]]:
        return self.rag_agent.query(message, k=k)

    async def respond(
        self,
        message: str,
        analysis: Dict[str, Any],
        contexts: List[Dict[str, Any]],
        location: Dict[str, Any] | None,
        police: List[Dict[str, Any]] | None,
        lawyers: List[Dict[str, Any]] | None,
    ) -> str:
        return await self.response_agent.generate(message, analysis, contexts, location, police, lawyers)

    def ingest(self, title: str, content: str, metadata: Dict[str, Any] | None = None) -> Dict[str, Any]:
        return self.rag_agent.ingest_document(title=title, content=content, metadata=metadata)

    def new_session(self) -> str:
        return str(uuid.uuid4())