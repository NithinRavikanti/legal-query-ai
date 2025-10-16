import re
from typing import List, Dict, Any, Optional
from utils.llm_provider import LLMProvider
from utils.legal_kb import get_ipc_section


class ResponseGeneratorAgent:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    @staticmethod
    def _extract_ipc_section(message: str) -> Optional[str]:
        m = message.lower()
        # Try to extract explicit "ipc section <num>" or "section <num>" patterns
        patterns = [
            r"ipc\s*section\s*(\d+)",
            r"section\s*(\d+)\s*ipc",
            r"section\s*(\d+)",
        ]
        for pat in patterns:
            g = re.search(pat, m)
            if g:
                return g.group(1)
        return None

    @staticmethod
    def _format_ipc_info(sec_no: str, data: Dict[str, Any]) -> str:
        nature_bits = []
        if isinstance(data.get("nature"), dict):
            nature = data["nature"]
            if nature.get("cognizable") is not None:
                nature_bits.append("Cognizable" if nature["cognizable"] else "Non-cognizable")
            if nature.get("bailable") is not None:
                nature_bits.append("Bailable" if nature["bailable"] else "Non-bailable")
            if nature.get("triable_by"):
                nature_bits.append(f"Triable by {nature['triable_by']}")
        nature_str = ", ".join(nature_bits) if nature_bits else ""
        also = data.get("also_see") or []
        also_str = "; ".join(also) if also else ""
        lines = [
            f"IPC Section {sec_no}: {data.get('name','').strip()}",
            f"Meaning: {data.get('meaning','').strip()}",
            f"Punishment: {data.get('punishment','').strip()}",
        ]
        if nature_str:
            lines.append(f"Nature: {nature_str}")
        ex = data.get("example")
        if ex:
            lines.append(f"Simple example: {ex}")
        if also_str:
            lines.append(f"Related sections: {also_str}")
        return "\n".join(lines)

    def _build_info_prompt(self, message: str, contexts: List[Dict[str, Any]]) -> str:
        ctx = "\n\n".join([f"[Doc:{c.get('metadata',{}).get('title','')}]\n{c.get('content','')}" for c in contexts])
        prompt = (
            "You are a concise legal explainer for Indian law. Answer ONLY with factual information, no empathy, no disclaimers, no steps, no moral advice.\n"
            f"User question: {message}\n"
            "Use the context below if relevant. If the user asks about a specific IPC/BNS section, return a compact summary with: 1) Name, 2) Meaning (one sentence), 3) Punishment, 4) Nature (cognizable/bailable/triable-by if known), 5) One simple example, 6) Related sections. Keep it under 120–150 words.\n"
            f"Context:\n{ctx}\n"
        )
        return prompt

    def _build_situational_prompt(
        self,
        message: str,
        intent: str,
        emotion: str,
        urgency: int,
        keywords: List[str],
        contexts: List[Dict[str, Any]],
        location: Dict[str, Any] | None,
        police: List[Dict[str, Any]] | None,
        lawyers: List[Dict[str, Any]] | None,
    ) -> str:
        ctx = "\n\n".join([f"[Doc:{c.get('metadata',{}).get('title','')}]\n{c.get('content','')}" for c in contexts])
        police_str = "\n".join([f"- {p.get('name','')} ({p.get('area','')}) {p.get('contact','') or ''}".strip() for p in (police or [])])
        lawyers_str = "\n".join([f"- {l.get('name','')} ({', '.join(l.get('specialization',[]) or [])}) {l.get('contact','') or ''}".strip() for l in (lawyers or [])])
        loc = ", ".join([x for x in [ (location or {}).get('city'), (location or {}).get('state') ] if x])
        need_location_hint = "Yes" if (not loc and (police or lawyers) == []) else "No"
        prompt = (
            "You are an empathetic legal assistant for India. Respond concisely with practical, step-by-step guidance.\n"
            f"User message: {message}\n"
            f"Detected intent: {intent}\n"
            f"Emotion: {emotion}, Urgency: {urgency}\n"
            f"Keywords: {', '.join(keywords)}\n"
            f"Location: {loc or 'Unknown'}\n"
            f"Relevant legal context:\n{ctx}\n"
            f"Nearby police stations:\n{(police_str or 'None')}\n"
            f"Nearby lawyers:\n{(lawyers_str or 'None')}\n"
            "Craft an answer that includes: 1) one empathy sentence, 2) key legal info, 3) next actions (clear, ordered), 4) when to involve authorities, 5) a brief disclaimer that this is information only. If location is unknown and user needs local help, politely ask for PIN code or city to fetch nearby police/lawyers."
        )
        return prompt

    async def generate(
        self,
        message: str,
        analysis: Dict[str, Any],
        contexts: List[Dict[str, Any]],
        location: Dict[str, Any] | None,
        police: List[Dict[str, Any]] | None,
        lawyers: List[Dict[str, Any]] | None,
    ) -> str:
        intent = analysis.get("intent")

        if intent == "legal_info":
            sec_no = self._extract_ipc_section(message)
            if sec_no:
                data = get_ipc_section(sec_no)
                if data:
                    return self._format_ipc_info(sec_no, data)
            # Fall back to LLM with strict informational prompt
            prompt = self._build_info_prompt(message, contexts)
            return await self.llm.generate(prompt)

        # Situational / emergency / lawyer search
        prompt = self._build_situational_prompt(
            message=message,
            intent=intent,
            emotion=analysis.get("emotion"),
            urgency=analysis.get("urgency_level"),
            keywords=analysis.get("keywords", []),
            contexts=contexts,
            location=location,
            police=police,
            lawyers=lawyers,
        )
        return await self.llm.generate(prompt)