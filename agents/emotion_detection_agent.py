from typing import Dict

class EmotionDetectionAgent:
    def detect(self, message: str) -> Dict[str, str | int]:
        m = message.lower()
        urgency = 2
        emotion = "neutral"
        if any(x in m for x in ["scared", "afraid", "terrified", "panic", "cry", "threat", "hurt", "violence", "assault", "rape", "stalking"]):
            urgency = 5
            emotion = "distressed"
        elif any(x in m for x in ["angry", "frustrated", "upset", "annoyed"]):
            urgency = 3
            emotion = "upset"
        elif any(x in m for x in ["confused", "uncertain", "unsure"]):
            urgency = 3
            emotion = "anxious"
        return {"emotion": emotion, "urgency_level": urgency}
