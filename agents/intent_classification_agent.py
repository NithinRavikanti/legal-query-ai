from typing import Dict

class IntentClassificationAgent:
    def classify(self, message: str) -> Dict[str, str]:
        m = message.lower()
        if any(x in m for x in ["help", "urgent", "immediately", "danger", "threat", "harass", "harassment", "assault", "rape", "kidnap", "violence", "stalking"]):
            return {"intent": "emergency", "category": "emergency_general"}
        if any(x in m for x in ["ipc", "section", "law", "legal", "what is", "explain", "meaning", "punishment"]):
            return {"intent": "legal_info", "category": "ipc_info"}
        if any(x in m for x in ["lawyer", "advocate", "attorney", "counsel"]):
            return {"intent": "lawyer_search", "category": "lawyer"}
        return {"intent": "general_query", "category": "general"}
