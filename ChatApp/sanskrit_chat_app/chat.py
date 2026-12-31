from __future__ import annotations

from textwrap import dedent

from .assessment import AssessmentEngine
from .llm import GeminiTutorClient
from .models import ChallengeAssessment, ChatTurn, ShlokaEntry
from .rag import CorpusRetriever


class ChatOrchestrator:
    def __init__(self, retriever: CorpusRetriever, assessor: AssessmentEngine, llm: GeminiTutorClient):
        self.retriever = retriever
        self.assessor = assessor
        self.llm = llm

    def welcome_message(self, challenge_options: list[ShlokaEntry]) -> str:
        preview_lines = [f"{index + 1}. {entry.devanagari}" for index, entry in enumerate(challenge_options[:3])]
        preview = "\n".join(preview_lines)
        return (
            "I am your Sanskrit chanting tutor. We will begin with a short chanting challenge, "
            "estimate your level, and then keep the whole journey inside this chat.\n\n"
            "Suggested opening challenge verses:\n"
            f"{preview}\n\n"
            "Record one of them, or ask me anything about pronunciation, meaning, grammar, or practice."
        )

    def assessment_summary(self, assessment: ChallengeAssessment) -> str:
        issue_summary = assessment.phoneme_issues[0].category if assessment.phoneme_issues else "none"
        return dedent(
            f"""
            Assessment complete.

            Timestamp: {assessment.timestamp}
            Level: {assessment.level}
            Overall score: {assessment.overall_score}
            Pronunciation: {assessment.pronunciation_score}
            Meter: {assessment.meter_score}
            Match confidence: {assessment.confidence_score}
            STT model: {assessment.stt_model_used}
            STT feedback: {assessment.stt_feedback}
            Main phoneme category: {issue_summary}

            Feedback: {assessment.feedback}
            
            Your next chanting tile is now ready below in the chat. Resolve the highlighted issues there, then continue to the next shloka.
            """
        ).strip()

    def answer(self, history: list[ChatTurn], user_message: str, assessment: ChallengeAssessment | None) -> str:
        hits = self.retriever.search(user_message, top_k=4)
        context = "\n\n".join(
            f"Source {hit.entry.record_id} ({hit.entry.source_group})\nDevanagari: {hit.entry.devanagari}\nSLP1: {hit.entry.slp1}"
            for hit in hits
        )
        if not context:
            context = "No strong retrieval context found in the local corpus."

        history_block = "\n".join(f"{turn.role}: {turn.content}" for turn in history[-8:])
        assessment_block = "No assessment yet."
        if assessment:
            assessment_block = (
                f"User level: {assessment.level}\n"
                f"Overall score: {assessment.overall_score}\n"
                f"Weakest area hint: pronunciation={assessment.pronunciation_score}, meter={assessment.meter_score}\n"
                f"Main phoneme issues: {[issue.category for issue in assessment.phoneme_issues[:3]]}"
            )

        if not self.llm.is_configured():
            return self._fallback_answer(user_message, hits, assessment)

        system_prompt = (
            "You are a Sanskrit chanting tutor in a ChatGPT-style conversational app. "
            "Be warm, concise, and actionable. Use the retrieved local corpus context. "
            "If the user asks about chanting, include one practical pronunciation tip. "
            "If the user asks about meaning or grammar, explain clearly in English and mention the cited source ids."
        )
        user_prompt = dedent(
            f"""
            Conversation history:
            {history_block}

            Assessment:
            {assessment_block}

            Retrieved context:
            {context}

            User message:
            {user_message}
            """
        ).strip()
        return self.llm.generate(system_prompt, user_prompt)

    def _fallback_answer(
        self,
        user_message: str,
        hits: list,
        assessment: ChallengeAssessment | None,
    ) -> str:
        intro = "Gemini is not configured, so this answer is using local retrieval only."
        level = f" Your current level is {assessment.level}." if assessment else ""
        if not hits:
            return f"{intro}{level} Ask about a shloka, meaning, grammar, or upload your challenge audio."

        best = hits[0].entry
        return (
            f"{intro}{level} The closest source I found is `{best.record_id}` from `{best.source_group}`.\n\n"
            f"Devanagari: {best.devanagari}\n"
            f"SLP1: {best.slp1}\n\n"
            "You can ask for meaning, pronunciation help, or a practice plan for this verse."
        )
