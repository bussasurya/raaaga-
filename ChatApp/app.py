from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from sanskrit_chat_app.assessment import AssessmentEngine
from sanskrit_chat_app.chat import ChatOrchestrator
from sanskrit_chat_app.config import get_settings, parse_speaker_filter
from sanskrit_chat_app.corpus import load_corpus, pick_challenge_shlokas
from sanskrit_chat_app.llm import GeminiTutorClient
from sanskrit_chat_app.models import ChallengeAssessment, ChatTurn, PracticeRecord
from sanskrit_chat_app.rag import CorpusRetriever
from sanskrit_chat_app.shloka_metadata import ShlokaMetadataStore
from sanskrit_chat_app.stt import GroqSpeechToTextClient, LocalWav2Vec2STTClient
from sanskrit_chat_app.user_history import AdaptiveShlokaSelector, UserHistoryStore


settings = get_settings()
st.set_page_config(page_title=settings.app_title, page_icon="🕉️", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource
def bootstrap():
    llm = GeminiTutorClient(settings.gemini_api_key, settings.gemini_model)
    metadata_llm = _build_metadata_llm_client()
    metadata_store = ShlokaMetadataStore(settings.shloka_metadata_cache, metadata_llm)
    corpus = load_corpus(
        settings.data_dir,
        metadata_by_record=metadata_store.cached_map(),
        allowed_speakers=parse_speaker_filter(settings.speaker_filter_csv),
    )
    challenge_options = pick_challenge_shlokas(corpus)
    retriever = CorpusRetriever(corpus)
    assessor = AssessmentEngine(retriever, settings.replay_dir)
    stt_provider = settings.stt_provider.strip().lower()
    if stt_provider in {"wav2vec2", "wav2vec2-local", "local-wav2vec2"}:
        stt_client = LocalWav2Vec2STTClient(settings.wav2vec2_model_dir)
    else:
        stt_client = GroqSpeechToTextClient(
            settings.groq_api_key,
            settings.groq_stt_model,
            fallback_model=settings.groq_stt_fallback_model,
        )
    orchestrator = ChatOrchestrator(retriever, assessor, llm)
    history_store = UserHistoryStore(settings.user_data_dir)
    selector = AdaptiveShlokaSelector(
        corpus,
        metadata_store=metadata_store,
        llm_tie_break_top_n=settings.llm_tie_break_top_n,
    )
    return corpus, challenge_options, stt_client, orchestrator, history_store, selector


def _build_metadata_llm_client():
    # Metadata generation is intentionally disabled in runtime.
    # We rely on the cached metadata file (data/shloka_metadata.json) only.
    return None


def init_state():
    _, challenge_options, _, orchestrator, history_store, _ = bootstrap()
    if "user_id" not in st.session_state:
        st.session_state.user_id = "guest"
    if "messages" not in st.session_state:
        st.session_state.messages = [ChatTurn(role="assistant", content=orchestrator.welcome_message(challenge_options))]
    if "assessment" not in st.session_state:
        st.session_state.assessment = None
    if "learning_queue" not in st.session_state:
        st.session_state.learning_queue = []
    if "practice_index" not in st.session_state:
        st.session_state.practice_index = 0
    if "practice_history" not in st.session_state:
        st.session_state.practice_history = []
    if "practice_results" not in st.session_state:
        st.session_state.practice_results = {}
    if "practice_feedback" not in st.session_state:
        st.session_state.practice_feedback = None
    if "available_options" not in st.session_state:
        st.session_state.available_options = []
    if "active_task" not in st.session_state:
        st.session_state.active_task = "choose_challenge"
    if "selected_challenge" not in st.session_state:
        st.session_state.selected_challenge = None
    if "user_profile" not in st.session_state:
        st.session_state.user_profile = history_store.load(st.session_state.user_id)
    if "force_meter_for_short_phrases" not in st.session_state:
        st.session_state.force_meter_for_short_phrases = False
    if "show_rl_debug_panel" not in st.session_state:
        st.session_state.show_rl_debug_panel = False
    if "rl_debug" not in st.session_state:
        st.session_state.rl_debug = {}
    if "journey_ended_early" not in st.session_state:
        st.session_state.journey_ended_early = False


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Noto+Serif+Devanagari:wght@400;500;600;700&display=swap');
        :root {
            --bg-1: #0b1020;
            --bg-2: #121a2b;
            --panel: rgba(15, 23, 42, 0.78);
            --line: rgba(255,255,255,0.08);
            --text: #f8fafc;
            --muted: #b6c2d1;
            --gold: #f6b73c;
            --teal: #58d4c6;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(88,212,198,0.22), transparent 30%),
                radial-gradient(circle at top right, rgba(246,183,60,0.18), transparent 26%),
                linear-gradient(160deg, var(--bg-1) 0%, var(--bg-2) 48%, #070b16 100%);
            color: var(--text);
            font-family: 'Manrope', sans-serif;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        .hero-shell, .glass-card, .progress-shell {
            border: 1px solid var(--line);
            background: linear-gradient(145deg, rgba(15,23,42,0.92), rgba(30,41,59,0.64));
            border-radius: 26px;
            padding: 1.2rem;
            box-shadow: 0 24px 80px rgba(0,0,0,0.24);
        }
        .hero-title { font-size: clamp(2.4rem, 4vw, 4.7rem); line-height: 0.95; font-weight: 800; margin: 0; letter-spacing: -0.05em; }
        .hero-copy, .micro-copy, .section-subtle { color: var(--muted); line-height: 1.7; }
        .eyebrow, .section-title { color: #f8d38d; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.85rem; }
        .verse-display { font-family: 'Noto Serif Devanagari', serif; font-size: clamp(1.5rem, 2vw, 2.25rem); line-height: 1.6; color: #fff7e2; }
        .slp-display { color: #7ee0d4; font-size: 1rem; }
        .metric-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin: 0.9rem 0 0.4rem 0; }
        .metric-chip { border: 1px solid rgba(255,255,255,0.08); border-radius: 18px; padding: 0.9rem 0.95rem; background: rgba(255,255,255,0.03); }
        .metric-chip .k { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; }
        .metric-chip .v { color: white; font-size: 1.2rem; font-weight: 800; margin-top: 0.2rem; }
        .chat-shell { border-radius: 24px; border: 1px solid var(--line); background: linear-gradient(180deg, rgba(15,23,42,0.86), rgba(15,23,42,0.72)); padding: 1.1rem; margin-top: 1.2rem; }
        [data-testid="stChatMessageContent"] { border-radius: 24px; border: 1px solid rgba(255,255,255,0.07); background: rgba(15, 23, 42, 0.56); }
        div.stButton > button { border-radius: 16px; min-height: 3rem; border: 1px solid rgba(255,255,255,0.1); background: linear-gradient(135deg, rgba(246,183,60,0.16), rgba(88,212,198,0.12)); color: white; font-weight: 700; }
        div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #f6b73c, #ffcf6f); color: #151515; border: none; }
        .marker-card { border-left: 4px solid #f6b73c; padding: 0.8rem 1rem; background: rgba(255,255,255,0.03); border-radius: 16px; margin-bottom: 0.8rem; }
        @media (max-width: 900px) { .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def save_uploaded_audio(uploaded_file, stem: str) -> Path:
    suffix = Path(getattr(uploaded_file, "name", "audio.wav")).suffix or ".wav"
    payload = uploaded_file.getbuffer() if hasattr(uploaded_file, "getbuffer") else uploaded_file.read()
    target = settings.temp_dir / f"{stem}{suffix}"
    target.write_bytes(payload)
    return target


def load_audio_bytes(audio_path: str | None) -> tuple[bytes | None, str]:
    if not audio_path:
        return None, "audio/wav"
    path = Path(audio_path)
    if not path.exists():
        return None, "audio/wav"
    mime_type = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
    return path.read_bytes(), mime_type


def pick_audio_source(recorder, uploaded):
    if recorder is not None:
        return recorder
    if uploaded is not None:
        return uploaded
    return None


def render_message(turn: ChatTurn):
    with st.chat_message(turn.role):
        st.markdown(turn.content)


def add_assistant_message(content: str):
    st.session_state.messages.append(ChatTurn(role="assistant", content=content))


def format_level_transition(initial_level: str | None, final_level: str | None) -> str | None:
    if not initial_level or not final_level:
        return None
    return f"{initial_level.strip().lower()}---->{final_level.strip().lower()}"


def render_sidebar(corpus):
    _, challenge_options, _, orchestrator, history_store, selector = bootstrap()
    with st.sidebar:
        st.markdown("### Learner Profile")
        user_id = st.text_input("User ID", value=st.session_state.user_id, help="History and adaptive practice are tracked per user.")
        if user_id != st.session_state.user_id:
            st.session_state.user_id = user_id.strip() or "guest"
            st.session_state.user_profile = history_store.load(st.session_state.user_id)
            reset_journey(challenge_options, orchestrator)
            st.rerun()

        profile = st.session_state.user_profile
        st.session_state.force_meter_for_short_phrases = st.checkbox(
            "Include meter for short phrases",
            value=st.session_state.force_meter_for_short_phrases,
            help="Short phrases skip meter by default because meter is usually more meaningful for padas or full shlokas.",
        )
        st.session_state.show_rl_debug_panel = st.checkbox(
            "Show RL selector debug panel",
            value=st.session_state.show_rl_debug_panel,
            help="Display policy parameters and candidate-level score breakdown for adaptive queue selection.",
        )
        weak_dimension = selector.infer_weak_dimension(profile.attempts)
        st.caption(f"Adaptive focus: {weak_dimension}")
        st.caption(f"Recorded attempts: {len(profile.attempts)}")
        if profile.attempts:
            recent = profile.attempts[-1]
            st.caption(f"Last score: {recent.overall_score}% on `{recent.record_id}`")
        if st.button("Reset This User Journey", use_container_width=True):
            reset_journey(challenge_options, orchestrator)
            st.session_state.user_profile = history_store.load(st.session_state.user_id)
            st.rerun()


def render_hero():
    st.markdown(
        """
        <section class="hero-shell">
            <div class="eyebrow">Guided Chant Journey</div>
            <h1 class="hero-title">Sanskrit Chant Studio</h1>
            <p class="hero-copy">
                A conversation-led chanting companion that now tracks timestamped STT feedback, Sanskrit-specific
                pronunciation markers, adaptive next-shloka selection, and replay clips for corrections.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_assessment_card(assessment: ChallengeAssessment):
    transcript_mode = getattr(assessment, "transcript_mode", "text")
    user_transcript = getattr(assessment, "transcript", "")
    reference_transcript = getattr(assessment, "reference_transcript", "")
    if not reference_transcript:
        reference_transcript = assessment.matched_shloka.devanagari

    with st.chat_message("assistant"):
        st.markdown("### Challenge Review")
        
        # Display the detailed feedback card prominently
        render_detailed_feedback_card(assessment)
        
        # Add collapsible technical details
        with st.expander("📊 Full Assessment Details", expanded=False):
            st.markdown(f"**Timestamp:** {assessment.timestamp}")
            st.markdown(f"**Reference shloka:** {assessment.matched_shloka.devanagari}")
            st.markdown(f"**STT pass:** {assessment.stt_model_used} ({assessment.stt_average_confidence})")
            st.markdown(f"**STT feedback:** {assessment.stt_feedback}")
            st.markdown(f"**Transcript mode:** {transcript_mode}")
            st.markdown(f"**User transcript:** {user_transcript}")
            st.markdown(f"**Reference transcript:** {reference_transcript}")
            st.markdown(f"**Meter in overall score:** {'Applied' if assessment.meter_applied else 'Skipped for short phrase'}")
            render_stt_segments(assessment)
            render_phoneme_feedback(assessment)
            render_replay_segments(assessment)


def render_metric_strip(result: ChallengeAssessment):
    meter_value = f"{result.meter_score}%" if result.meter_applied else "N/A"
    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric-chip"><div class="k">Accuracy</div><div class="v">{result.overall_score}%</div></div>
            <div class="metric-chip"><div class="k">Pronunciation</div><div class="v">{result.pronunciation_score}%</div></div>
            <div class="metric-chip"><div class="k">Meter</div><div class="v">{meter_value}</div></div>
            <div class="metric-chip"><div class="k">Match</div><div class="v">{result.confidence_score}%</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_performance_level_color(level: str) -> str:
    """Return color code for performance level"""
    if level == "Beginner":
        return "#ff9999"  # Light red
    elif level == "Intermediate":
        return "#ffd700"  # Gold
    else:  # Pro
        return "#58d4c6"  # Teal


def get_performance_level_emoji(level: str) -> str:
    """Return emoji for performance level"""
    if level == "Beginner":
        return "🌱"
    elif level == "Intermediate":
        return "⭐"
    else:  # Pro
        return "🏆"


def oral_movement_tip_for_category(category: str) -> str:
    tips = {
        "aspirated-stop": "Use a soft puff of air after the consonant (like `kh`, `gh`, `th`, `dh`, `ph`), and keep the jaw relaxed so the breath release is audible.",
        "retroflex": "Curl the tongue tip slightly back toward the roof of the mouth (not against teeth), then release cleanly.",
        "dental": "Touch the upper front teeth lightly with the tongue tip for `t/d/n` sounds; avoid pushing the tongue too far back.",
        "palatal": "Lift the middle of the tongue toward the hard palate for a brighter `c/ch/j` quality, with crisp attack.",
        "labial": "Close both lips fully for `p/b/m`, then release gently without extra jaw tension.",
        "long-vowel": "Hold the vowel for one extra beat with steady airflow; keep mouth shape stable and avoid clipping the ending.",
        "short-vowel": "Keep the vowel brief and light; move quickly to the next consonant without stretching it.",
        "anusvara-visarga": "For `ṁ/ṃ`, add a gentle nasal resonance; for `ḥ`, release a soft final breath without swallowing the ending.",
        "consonant-cluster": "Split the cluster into two micro-beats while practicing, then reconnect smoothly at normal pace.",
    }
    return tips.get(category, "Keep lips and tongue movements deliberate, and chant one word at a time before full-speed recitation.")


def build_motivation_message(result: ChallengeAssessment) -> str:
    if result.overall_score >= 85:
        return "Excellent control. Keep this consistency and challenge yourself with a slightly faster but still clear recitation."
    if result.overall_score >= 70:
        return "Strong progress. You are close to Pro quality; one focused repetition cycle can noticeably sharpen clarity."
    if result.overall_score >= 50:
        return "Good effort. You are building a solid base, and steady daily practice will move this score up quickly."
    return "Every attempt counts. Slow down, isolate one difficult word, and repeat it three times; improvement will come faster than you expect."


def calculate_articulation_score(result: ChallengeAssessment) -> float:
    articulation_categories = {"aspirated-stop", "retroflex", "dental", "palatal", "labial", "consonant-cluster"}
    articulation_issues = [issue for issue in result.phoneme_issues if issue.category in articulation_categories]
    articulation_penalty = min(45.0, len(articulation_issues) * 12.0)
    return max(0.0, result.pronunciation_score - articulation_penalty)


def render_detailed_feedback_card(result: ChallengeAssessment):
    """Render a comprehensive, detailed feedback card after chanting"""
    level = result.level
    color = get_performance_level_color(level)
    emoji = get_performance_level_emoji(level)
    
    # Determine score interpretation
    score_message = ""
    if result.overall_score >= 85:
        score_message = "Excellent chanting! Keep up this consistent quality."
    elif result.overall_score >= 70:
        score_message = "Good effort! With practice, you'll reach Pro level."
    elif result.overall_score >= 50:
        score_message = "Nice attempt! Focus on the areas highlighted below to improve."
    else:
        score_message = "Keep practicing! Start with slower pacing and clearer vowels."
    
    # Identify key strengths and weaknesses
    articulation_score = calculate_articulation_score(result)
    scores_dict = {
        "Pronunciation": result.pronunciation_score,
        "Confidence": result.confidence_score,
        "Articulation": articulation_score,
    }
    scores_dict = {k: v for k, v in scores_dict.items() if v is not None}
    
    strongest = max(scores_dict.items(), key=lambda x: x[1]) if scores_dict else ("Overall", result.overall_score)
    weakest = min(scores_dict.items(), key=lambda x: x[1]) if scores_dict else ("Overall", result.overall_score)
    
    # Build phoneme issues summary
    phoneme_summary = ""
    if result.phoneme_issues:
        top_issues = result.phoneme_issues[:2]
        issues_text = " • ".join([f"{issue.category.replace('-', ' ').title()}" for issue in top_issues])
        phoneme_summary = f"<div style='margin-bottom: 1.2rem;'><strong style='color: #ffd700;'>Areas to refine:</strong> {issues_text}</div>"

    oral_guidance = []
    if result.phoneme_issues:
        for issue in result.phoneme_issues[:3]:
            oral_guidance.append(
                f"`{issue.expected}`: {oral_movement_tip_for_category(issue.category)}"
            )
    else:
        oral_guidance.append("Maintain open-throat chanting, steady airflow, and clear syllable boundaries from start to end.")
    oral_guidance_html = "".join([f"<li style='margin-bottom: 0.55rem;'>{tip}</li>" for tip in oral_guidance])
    motivation_message = build_motivation_message(result)
    
    # Get specific recommendations
    recommendations = []
    if result.pronunciation_score < 70:
        recommendations.append("Slow down and focus on clear pronunciation of each syllable")
    if result.meter_applied and result.meter_score < 70:
        recommendations.append("Work on maintaining the rhythmic meter throughout")
    if result.confidence_score < 70:
        recommendations.append("Listen to the reference guide and match word-by-word")
    if not recommendations:
        recommendations.append("Excellent work! Challenge yourself with harder verses next")
    
    recommendations_html = "".join([f"<li style='margin-bottom: 0.5rem;'>{rec}</li>" for rec in recommendations])
    
    html_content = f"""
    <div style="
        border-radius: 24px;
        padding: 1.5rem;
        background: linear-gradient(135deg, rgba(150, 100, 150, 0.2), rgba(88, 212, 198, 0.08));
        border: 2px solid {color};
        margin: 1rem 0;
        color: #f8fafc;
        font-family: Manrope, sans-serif;
    ">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.2rem;">
            <div>
                <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.1em; color: #b6c2d1; margin-bottom: 0.3rem;">Your Performance</div>
                <div style="font-size: 2.2rem; font-weight: 800; color: {color};">{emoji} {level} Level</div>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 3rem; font-weight: 800; color: {color};">{result.overall_score}%</div>
                <div style="font-size: 0.85rem; color: #b6c2d1; margin-top: 0.5rem;">Overall Score</div>
            </div>
        </div>
        
        <div style="background: rgba(255, 255, 255, 0.05); border-radius: 16px; padding: 1rem; margin-bottom: 1.2rem; border-left: 4px solid {color};">
            <div style="color: #f8fafc; line-height: 1.6; font-size: 0.95rem;">{score_message}</div>
        </div>

        <div style="background: rgba(88, 212, 198, 0.10); border-radius: 16px; padding: 1rem; margin-bottom: 1.2rem; border-left: 4px solid #58d4c6;">
            <div style="font-size: 0.9rem; font-weight: 700; color: #58d4c6; margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.08em;">Coach Notes</div>
            <div style="color: #e2e8f0; line-height: 1.6; font-size: 0.95rem;">{result.feedback}</div>
        </div>
        
        <div style="margin-bottom: 1.2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;">Detailed Breakdown</div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem;">
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 0.9rem; text-align: center;">
                    <div style="color: #b6c2d1; font-size: 0.8rem; margin-bottom: 0.4rem;">Pronunciation</div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: #ffd700;">{result.pronunciation_score}%</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 0.9rem; text-align: center;">
                    <div style="color: #b6c2d1; font-size: 0.8rem; margin-bottom: 0.4rem;">Confidence</div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: #58d4c6;">{result.confidence_score}%</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 0.9rem; text-align: center;">
                    <div style="color: #b6c2d1; font-size: 0.8rem; margin-bottom: 0.4rem;">Articulation</div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: #f6b73c;">{articulation_score:.1f}%</div>
                </div>
            </div>
        </div>
        
        <div style="margin-bottom: 1.2rem;">
            <div style="color: #f8fafc; font-weight: 600; margin-bottom: 0.5rem;">✅ Strength: <span style="color: #58d4c6;">{strongest[0]} ({strongest[1]:.0f}%)</span></div>
            <div style="color: #f8fafc; font-weight: 600;">🎯 Focus Area: <span style="color: #ffd700;">{weakest[0]} ({weakest[1]:.0f}%)</span></div>
        </div>
        
        {phoneme_summary}

        <div style="margin-bottom: 1.2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;">Oral Movement Guidance</div>
            <ul style="color: #d1d5db; line-height: 1.8; margin: 0; padding-left: 1.5rem;">
                {oral_guidance_html}
            </ul>
        </div>

        <div>
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em;">Next Steps</div>
            <ul style="color: #d1d5db; line-height: 1.8; margin: 0; padding-left: 1.5rem;">
                {recommendations_html}
            </ul>
        </div>

        <div style="margin-top: 1.2rem; padding: 0.9rem; border-radius: 12px; background: rgba(246, 183, 60, 0.12); border: 1px solid rgba(246, 183, 60, 0.35);">
            <div style="font-size: 0.82rem; color: #f6b73c; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.3rem;">Motivation</div>
            <div style="color: #f8fafc; line-height: 1.55;">{motivation_message}</div>
        </div>
    </div>
    """
    
    components.html(html_content, height=760, scrolling=True)


def render_stt_segments(assessment: ChallengeAssessment):
    if not assessment.stt_segments:
        return
    st.markdown("**Timestamped STT feedback:**")
    for segment in assessment.stt_segments[:6]:
        st.markdown(
            f"- `{segment.start:.2f}s - {segment.end:.2f}s` {segment.text} "
            f"(confidence logprob {segment.confidence:.2f})"
        )


def render_phoneme_feedback(assessment: ChallengeAssessment):
    if not assessment.phoneme_issues:
        if assessment.mispronunciations:
            st.markdown("**Pronunciation fixes:**")
            for issue in assessment.mispronunciations:
                st.markdown(f"- {issue}")
        return

    st.markdown("**Phoneme-category feedback:**")
    for issue in assessment.phoneme_issues:
        timing = ""
        if issue.start is not None and issue.end is not None:
            timing = f" `{issue.start:.2f}s-{issue.end:.2f}s`"
        st.markdown(f"- `{issue.category}`{timing}: {issue.message}")


def render_replay_segments(assessment: ChallengeAssessment):
    if not assessment.replay_segments:
        return
    st.markdown("**Replay correction markers (your attempt + reference guide):**")
    for replay in assessment.replay_segments:
        st.markdown(
            f"""
            <div class="marker-card">
                <strong>{replay.label}</strong><br/>
                Marker: {replay.marker_text}<br/>
                Window: {replay.start:.2f}s to {replay.end:.2f}s
            </div>
            """,
            unsafe_allow_html=True,
        )
        audio_bytes, mime_type = load_audio_bytes(replay.audio_path)
        if audio_bytes:
            st.audio(audio_bytes, format=mime_type)


def get_entry_by_id(corpus, record_id: str | None):
    if not record_id:
        return None
    for entry in corpus:
        if entry.record_id == record_id:
            return entry
    return None


def get_current_practice_entry(corpus):
    queue_ids = st.session_state.learning_queue
    if not queue_ids or st.session_state.practice_index >= len(queue_ids):
        return None
    return get_entry_by_id(corpus, queue_ids[st.session_state.practice_index])


def infer_weak_dimension(assessment: ChallengeAssessment) -> str:
    articulation_categories = {"aspirated-stop", "retroflex", "dental", "palatal", "labial", "consonant-cluster"}
    articulation_issues = [issue for issue in assessment.phoneme_issues if issue.category in articulation_categories]
    articulation_penalty = min(45.0, len(articulation_issues) * 12.0)
    articulation_score = max(0.0, assessment.pronunciation_score - articulation_penalty)

    scores = {
        "pronunciation": assessment.pronunciation_score,
        "confidence": assessment.confidence_score,
        "articulation": articulation_score,
    }
    return min(scores, key=scores.get)


def build_learning_queue(assessment: ChallengeAssessment, selector: AdaptiveShlokaSelector):
    profile = st.session_state.user_profile
    weak_dimension = infer_weak_dimension(assessment)
    queue = selector.select_queue(
        profile=profile,
        current_level=assessment.level,
        weak_dimension=weak_dimension,
        exclude_record_id=assessment.matched_shloka.record_id,
        size=4,
    )
    st.session_state.rl_debug = selector.get_last_selection_debug()
    st.session_state.learning_queue = [entry.record_id for entry in queue]
    st.session_state.practice_index = 0
    st.session_state.practice_history = []
    st.session_state.practice_results = {}
    st.session_state.practice_feedback = None


def update_user_profile(attempt: ChallengeAssessment, selector: AdaptiveShlokaSelector, history_store: UserHistoryStore):
    weak_dimension = infer_weak_dimension(attempt)
    record = PracticeRecord(
        timestamp=attempt.timestamp,
        record_id=attempt.matched_shloka.record_id,
        overall_score=attempt.overall_score,
        pronunciation_score=attempt.pronunciation_score,
        meter_score=attempt.meter_score,
        confidence_score=attempt.confidence_score,
        level=attempt.level,
        weak_dimension=weak_dimension,
        meter_applied=attempt.meter_applied,
        used_stt_fallback="re-checked with the larger model" in attempt.stt_feedback.lower(),
    )
    profile = history_store.append_attempt(st.session_state.user_id, record)
    profile = selector.record_outcome(profile, record)
    history_store.save(profile)
    st.session_state.user_profile = profile


def build_choice_response(label: str, entry, orchestrator: ChatOrchestrator, challenge_options=None):
    if label.startswith("Verse ") and challenge_options:
        index = int(label.split()[-1]) - 1
        if 0 <= index < len(challenge_options):
            chosen = challenge_options[index]
            st.session_state.selected_challenge = chosen.record_id
            st.session_state.active_task = "challenge_record"
            return f"Selected verse {index + 1}: {chosen.devanagari}. The challenge recording tile is ready below."
        return "That verse number is not available."

    if entry is None:
        return "Choose a shloka first and I will guide the next step from there."

    if label == "Meaning":
        return orchestrator.answer(st.session_state.messages, f"Explain the meaning of this shloka in simple English: {entry.devanagari}", st.session_state.assessment)
    if label == "Pronunciation Tips":
        result = st.session_state.practice_results.get(entry.record_id) or st.session_state.assessment
        if result and result.phoneme_issues:
            return "Pronunciation help:\n\n" + "\n".join(f"- {issue.message}" for issue in result.phoneme_issues[:3])
        return "Pronunciation help:\n\n- Begin slowly.\n- Hold long vowels clearly.\n- Match the reference phrase by phrase."
    if label == "Grammar":
        return orchestrator.answer(st.session_state.messages, f"Explain the grammar and sandhi of this shloka: {entry.devanagari}", st.session_state.assessment)
    if label == "Practice Strategy":
        return f"For `{entry.record_id}`:\n\n- Listen once.\n- Repeat in two chunks.\n- Re-record and use the replay markers to fix the weakest word."
    if label == "Previous":
        st.session_state.practice_index = max(0, st.session_state.practice_index - 1)
        return "Moved to the previous chant tile."
    if label == "Next":
        st.session_state.practice_index = min(len(st.session_state.learning_queue) - 1, st.session_state.practice_index + 1)
        return "Moved to the next chant tile."
    if label == "Restart" and challenge_options is not None:
        reset_journey(challenge_options, orchestrator)
        return "Journey restarted. Choose a verse and begin again."
    return "Use the active card options in chat and I will keep the flow moving."


def handle_chat_query(corpus, challenge_options, orchestrator: ChatOrchestrator):
    if prompt := st.chat_input("Ask anything about pronunciation, grammar, meaning, or your current quest"):
        st.session_state.messages.append(ChatTurn(role="user", content=prompt))
        normalized = prompt.strip().lower()
        options_map = {option.lower(): option for option in st.session_state.available_options}
        if normalized in {"1", "2", "3"}:
            options_map[normalized] = f"Verse {normalized}"
        current_entry = get_current_practice_entry(corpus)
        selected_entry = get_entry_by_id(corpus, st.session_state.selected_challenge)
        target_entry = current_entry or selected_entry
        if normalized in options_map:
            answer = build_choice_response(options_map[normalized], target_entry, orchestrator, challenge_options=challenge_options)
        else:
            answer = orchestrator.answer(st.session_state.messages, prompt, st.session_state.assessment)
        add_assistant_message(answer)
        st.rerun()


def reset_journey(challenge_options, orchestrator):
    st.session_state.assessment = None
    st.session_state.learning_queue = []
    st.session_state.practice_index = 0
    st.session_state.practice_history = []
    st.session_state.practice_results = {}
    st.session_state.practice_feedback = None
    st.session_state.rl_debug = {}
    st.session_state.selected_challenge = None
    st.session_state.active_task = "choose_challenge"
    st.session_state.messages = [ChatTurn(role="assistant", content=orchestrator.welcome_message(challenge_options))]
    st.session_state.journey_ended_early = False


def render_rl_debug_panel():
    if not st.session_state.show_rl_debug_panel:
        return

    debug = st.session_state.rl_debug
    with st.expander("RL Selector Debug", expanded=False):
        if not debug:
            st.info("No adaptive selection run yet. Complete an assessment to build a queue and see debug details.")
            return

        policy = debug.get("policy", {})
        st.markdown(
            " | ".join(
                [
                    f"**Level**: {debug.get('current_level', 'N/A')}",
                    f"**Weak Dimension**: {debug.get('weak_dimension', 'N/A')}",
                    f"**Allowed Difficulty**: {', '.join(debug.get('allowed_difficulties', [])) or 'N/A'}",
                    f"**Candidates**: {debug.get('candidates_considered', 0)}",
                    f"**Attempts Seen**: {debug.get('attempts_seen', 0)}",
                ]
            )
        )
        st.markdown(
            " | ".join(
                [
                    f"**Epsilon**: {policy.get('epsilon', 0.0)}",
                    f"**Temperature**: {policy.get('temperature', 0.0)}",
                    f"**LLM Tie-Break Top-N**: {debug.get('llm_tie_break_top_n', 0)}",
                    f"**LLM Tie-Break IDs**: {', '.join(debug.get('llm_tie_break_applied_ids', [])) or 'None'}",
                    f"**Selected IDs**: {', '.join(debug.get('selected_ids', [])) or 'None'}",
                ]
            )
        )

        rows = debug.get("candidate_breakdown", [])
        if rows:
            st.dataframe(rows, use_container_width=True, height=360)
        else:
            st.caption("No candidate breakdown available.")


def render_progress_tracker(corpus):
    queue_ids = st.session_state.learning_queue
    if not queue_ids:
        return
    completed = sum(
        1 for record_id in queue_ids
        if record_id in st.session_state.practice_results and st.session_state.practice_results[record_id].overall_score >= 50
    )
    total = len(queue_ids)
    current_entry = get_current_practice_entry(corpus)
    with st.container(border=True):
        st.markdown("#### Practice Progress")
        st.progress(completed / total if total else 0, text=f"{completed}/{total} chant tiles cleared")
        if current_entry:
            st.markdown(f"**Current focus:** {current_entry.devanagari}")
        weak_dimension = bootstrap()[-1].infer_weak_dimension(st.session_state.user_profile.attempts)
        st.markdown(f"**Adaptive focus:** {weak_dimension}")


def render_quest_path(corpus):
    queue_ids = st.session_state.learning_queue
    if not queue_ids:
        return
    current_index = st.session_state.practice_index
    cards = []
    for index, record_id in enumerate(queue_ids):
        entry = get_entry_by_id(corpus, record_id)
        result = st.session_state.practice_results.get(record_id)
        status = "Accomplished" if result and result.overall_score >= 50 else "Current Quest" if index == current_index else "Upcoming"
        caption = f"Best score: {result.overall_score}%" if result else "Selected by adaptive policy."
        cards.append(
            f"""
            <div style="border-radius:22px;padding:1rem;border:1px solid rgba(255,255,255,0.08);background:rgba(255,255,255,0.03);min-height:122px;">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;color:#b6c2d1;">Quest {index + 1}</div>
                <div style="font-weight:800;color:white;line-height:1.35;margin-bottom:0.55rem;">{entry.devanagari}</div>
                <div style="color:#ffd88a;font-size:0.92rem;">{status}</div>
                <div style="color:#b6c2d1;font-size:0.92rem;margin-top:0.35rem;">{caption}</div>
            </div>
            """
        )
    components.html(
        f"""
        <div style="border-radius:24px;padding:1.1rem;border:1px solid rgba(255,255,255,0.08);background:linear-gradient(180deg, rgba(17,24,39,0.9), rgba(15,23,42,0.78));color:#f8fafc;font-family:Manrope,sans-serif;">
            <div class="section-title">Adaptive Quest Path</div>
            <div class="section-subtle">The next shlokas are ranked from your stored history and recent weaknesses.</div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(180px, 1fr));gap:1rem;margin-top:1rem;">{''.join(cards)}</div>
        </div>
        """,
        height=280,
        scrolling=False,
    )


def render_options_prompt(corpus):
    current_entry = get_current_practice_entry(corpus)
    selected_entry = get_entry_by_id(corpus, st.session_state.selected_challenge)
    base = ["Meaning", "Pronunciation Tips", "Grammar", "Practice Strategy", "Restart"]
    if st.session_state.assessment is None:
        options = ["Verse 1", "Verse 2", "Verse 3", *base]
    elif current_entry or selected_entry:
        options = ["Meaning", "Pronunciation Tips", "Grammar", "Practice Strategy", "Previous", "Next", "Restart"]
    else:
        options = base
    st.session_state.available_options = options
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="section-title">Reply In Chat</div>
            <p class="micro-copy">Type one of these options in the doubt chat: <strong>{' | '.join(options)}</strong></p>
            <p class="micro-copy">Current task: <strong>{st.session_state.active_task}</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_waiting_card():
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-title">Awaiting Your Choice</div>
            <div class="verse-display">Choose the next action in chat.</div>
            <p class="micro-copy">Start by typing <strong>Verse 1</strong>, <strong>Verse 2</strong>, or <strong>Verse 3</strong>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def assess_audio(audio_source, selected_entry, action_key: str):
    _, _, stt_client, orchestrator, history_store, selector = bootstrap()
    if not audio_source:
        st.warning("Please record or upload audio first.")
        return None
    audio_path = save_uploaded_audio(audio_source, action_key)
    try:
        with st.spinner("Assessing your chant..."):
            transcription = stt_client.transcribe(
                audio_path,
                reference_text=selected_entry.devanagari,
                reference_audio_path=Path(selected_entry.audio_path) if selected_entry.audio_path else None,
            )
    except Exception as exc:
        st.error(f"STT transcription failed: {exc}")
        return None
    assessment = orchestrator.assessor.assess(
        transcription,
        selected_entry,
        audio_path=audio_path,
        include_meter_for_short_phrases=st.session_state.force_meter_for_short_phrases,
    )
    update_user_profile(assessment, selector, history_store)
    return assessment


def render_challenge_flow(selected_entry):
    _, _, _, orchestrator, _, selector = bootstrap()
    with st.container(border=True):
        st.markdown('<div class="section-title">Opening Challenge</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="verse-display">{selected_entry.devanagari}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="slp-display">{selected_entry.slp1}</div>', unsafe_allow_html=True)
        audio_bytes, mime_type = load_audio_bytes(selected_entry.audio_path)
        if audio_bytes:
            st.audio(audio_bytes, format=mime_type)
        recorder = st.audio_input("Record your challenge here", key="challenge_recorder") if hasattr(st, "audio_input") else None
        uploaded = st.file_uploader("Or upload challenge audio", type=["wav", "mp3", "m4a", "ogg"], key="challenge_uploader")
        if st.button("Assess This Chant", type="primary", use_container_width=True, key="challenge_assess"):
            audio_source = pick_audio_source(recorder, uploaded)
            assessment = assess_audio(audio_source, selected_entry, "challenge_audio")
            if assessment is None:
                st.stop()
            st.session_state.assessment = assessment
            build_learning_queue(assessment, selector)
            st.session_state.active_task = "practice_record"
            add_assistant_message(orchestrator.assessment_summary(assessment))
            st.rerun()


def render_attempt_metrics(result: ChallengeAssessment):
    transcript_mode = getattr(result, "transcript_mode", "text")
    user_transcript = getattr(result, "transcript", "")
    reference_transcript = getattr(result, "reference_transcript", "")
    if not reference_transcript:
        reference_transcript = result.matched_shloka.devanagari

    # Display the detailed feedback card prominently
    render_detailed_feedback_card(result)
    
    # Add collapsible technical details section
    with st.expander("📋 Detailed Technical Feedback", expanded=False):
        st.markdown(f"**Transcript mode:** {transcript_mode}")
        st.markdown(f"**User transcript:** {user_transcript}")
        st.markdown(f"**Reference transcript:** {reference_transcript}")
        st.markdown(f"**Timestamp:** {result.timestamp}")
        st.markdown(f"**STT:** {result.stt_model_used} | {result.stt_feedback}")
        st.markdown(f"**Meter in overall score:** {'Applied' if result.meter_applied else 'Skipped for short phrase'}")
        render_stt_segments(result)
        render_phoneme_feedback(result)
        render_replay_segments(result)


def render_detailed_improvement_report():
    """Render a comprehensive improvement report for the journey"""
    initial = st.session_state.assessment
    if not initial or not st.session_state.practice_results:
        st.warning("No practice data available to generate a report.")
        return
    
    practice_scores = list(st.session_state.practice_results.values())
    best_practice = max(practice_scores, key=lambda x: x.overall_score)
    avg_practice = sum(p.overall_score for p in practice_scores) / len(practice_scores)
    
    cleared = sum(1 for p in practice_scores if p.overall_score >= 50)
    total_attempts = len(practice_scores)
    
    # Calculate improvements
    score_improvement = best_practice.overall_score - initial.overall_score
    pronunciation_improvement = best_practice.pronunciation_score - initial.pronunciation_score
    confidence_improvement = best_practice.confidence_score - initial.confidence_score
    meter_improvement = (best_practice.meter_score - initial.meter_score) if initial.meter_applied and best_practice.meter_applied else 0
    
    # Determine level progression
    initial_level = initial.level
    final_level = best_practice.level
    level_transition = format_level_transition(initial_level, final_level)
    level_emoji_initial = get_performance_level_emoji(initial_level)
    level_emoji_final = get_performance_level_emoji(final_level)
    
    # Determine if improved
    improved = score_improvement > 0
    improvement_color = "#58d4c6" if improved else "#ffa07a"
    improvement_icon = "📈" if improved else "➡️"
    
    html_report = f"""
    <div style="
        border-radius: 24px;
        padding: 2rem;
        background: linear-gradient(135deg, rgba(88, 212, 198, 0.15), rgba(246, 183, 60, 0.12));
        border: 2px solid {improvement_color};
        margin: 1rem 0;
        color: #f8fafc;
        font-family: Manrope, sans-serif;
    ">
        <div style="text-align: center; margin-bottom: 2rem;">
            <div style="font-size: 1.2rem; text-transform: uppercase; letter-spacing: 0.1em; color: #b6c2d1; margin-bottom: 0.5rem;">🎊 Journey Complete</div>
            <div style="font-size: 2.5rem; font-weight: 800; color: #f8fafc; margin-bottom: 0.5rem;">Your Progress Report</div>
        </div>
        
        <!-- Level Progression -->
        <div style="margin-bottom: 2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.08em;">Level Progression</div>
            <div style="font-size: 1rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.9rem;">
                Transition: {level_transition or "n/a"}
            </div>
            <div style="display: flex; align-items: center; justify-content: space-around; padding: 1.5rem; background: rgba(255, 255, 255, 0.05); border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.1);">
                <div style="text-align: center;">
                    <div style="font-size: 3rem; margin-bottom: 0.5rem;">{level_emoji_initial}</div>
                    <div style="font-size: 1rem; font-weight: 600; color: #f8fafc;">{initial_level}</div>
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-top: 0.5rem;">Starting Level</div>
                </div>
                <div style="font-size: 2rem; color: {improvement_color}; font-weight: 800;">{improvement_icon}</div>
                <div style="text-align: center;">
                    <div style="font-size: 3rem; margin-bottom: 0.5rem;">{level_emoji_final}</div>
                    <div style="font-size: 1rem; font-weight: 600; color: {improvement_color};">{final_level}</div>
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-top: 0.5rem;">Ending Level</div>
                </div>
            </div>
        </div>
        
        <!-- Score Metrics -->
        <div style="margin-bottom: 2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.08em;">Score Evolution</div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;">
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem; text-align: center;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.4rem;">Initial Score</div>
                    <div style="font-size: 2rem; font-weight: 800; color: #ffd700;">{initial.overall_score}%</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem; text-align: center;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.4rem;">Best Score</div>
                    <div style="font-size: 2rem; font-weight: 800; color: #58d4c6;">{best_practice.overall_score}%</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem; text-align: center;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.4rem;">Average Score</div>
                    <div style="font-size: 2rem; font-weight: 800; color: #f6b73c;">{avg_practice:.1f}%</div>
                </div>
                <div style="background: rgba({88 if improved else 255}, {212 if improved else 160}, {198 if improved else 122}, 0.2); border: 1px solid {improvement_color}; border-radius: 12px; padding: 1.2rem; text-align: center;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.4rem;">Improvement</div>
                    <div style="font-size: 2rem; font-weight: 800; color: {improvement_color};">{'+' if improved else ''}{score_improvement:.1f}%</div>
                </div>
            </div>
        </div>
        
        <!-- Component Improvements -->
        <div style="margin-bottom: 2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.08em;">Component Improvements</div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;">
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem;">📢 Pronunciation</div>
                    <div style="display: flex; align-items: baseline; gap: 0.5rem; margin-bottom: 0.5rem;">
                        <div style="font-size: 1.5rem; font-weight: 800; color: #ffd700;">{initial.pronunciation_score}%</div>
                        <div style="font-size: 1.2rem; color: #b6c2d1;">→</div>
                        <div style="font-size: 1.5rem; font-weight: 800; color: #58d4c6;">{best_practice.pronunciation_score}%</div>
                    </div>
                    <div style="font-size: 0.8rem; color: {improvement_color if pronunciation_improvement >= 0 else '#ffa07a'}; font-weight: 600;">{'+' if pronunciation_improvement >= 0 else ''}{pronunciation_improvement:.1f}% change</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem;">🎯 Word Match</div>
                    <div style="display: flex; align-items: baseline; gap: 0.5rem; margin-bottom: 0.5rem;">
                        <div style="font-size: 1.5rem; font-weight: 800; color: #ffd700;">{initial.confidence_score}%</div>
                        <div style="font-size: 1.2rem; color: #b6c2d1;">→</div>
                        <div style="font-size: 1.5rem; font-weight: 800; color: #58d4c6;">{best_practice.confidence_score}%</div>
                    </div>
                    <div style="font-size: 0.8rem; color: {improvement_color if confidence_improvement >= 0 else '#ffa07a'}; font-weight: 600;">{'+' if confidence_improvement >= 0 else ''}{confidence_improvement:.1f}% change</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 0.8rem;">⏯️ Meter</div>
                    <div style="display: flex; align-items: baseline; gap: 0.5rem; margin-bottom: 0.5rem;">
                        <div style="font-size: 1.5rem; font-weight: 800; color: #ffd700;">{'N/A' if not initial.meter_applied else f'{initial.meter_score}%'}</div>
                        <div style="font-size: 1.2rem; color: #b6c2d1;">→</div>
                        <div style="font-size: 1.5rem; font-weight: 800; color: #58d4c6;">{'N/A' if not best_practice.meter_applied else f'{best_practice.meter_score}%'}</div>
                    </div>
                    <div style="font-size: 0.8rem; color: {improvement_color if meter_improvement >= 0 else '#ffa07a'}; font-weight: 600;">{'+' if meter_improvement >= 0 else ''}{meter_improvement:.1f}% change</div>
                </div>
            </div>
        </div>
        
        <!-- Session Stats -->
        <div style="margin-bottom: 2rem;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #f8fafc; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.08em;">Session Statistics</div>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem;">
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.5rem;">Tiles Cleared</div>
                    <div style="font-size: 2rem; font-weight: 800; color: #58d4c6;">{cleared}/{total_attempts}</div>
                    <div style="font-size: 0.75rem; color: #b6c2d1; margin-top: 0.5rem;">{(cleared/total_attempts*100):.0f}% success rate</div>
                </div>
                <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 0.8rem; color: #b6c2d1; margin-bottom: 0.5rem;">Total Attempts</div>
                    <div style="font-size: 2rem; font-weight: 800; color: #ffd700;">{total_attempts}</div>
                    <div style="font-size: 0.75rem; color: #b6c2d1; margin-top: 0.5rem;">practice tiles completed</div>
                </div>
            </div>
        </div>
        
        <!-- Recommendation -->
        <div style="padding: 1.2rem; background: rgba(88, 212, 198, 0.1); border-radius: 16px; border-left: 4px solid #58d4c6;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #58d4c6; margin-bottom: 0.5rem; text-transform: uppercase; letter-spacing: 0.08em;">💡 Recommendation</div>
            <div style="color: #f8fafc; line-height: 1.6;">
                {'✨ Excellent progress! You\'ve improved significantly. Continue practicing more challenging verses to reach Pro level consistently.' if score_improvement > 10 else 'Great effort! Keep practicing regularly to build consistency and reach the next level.' if improved else 'Keep pushing! More practice with focus on your weak areas will help you improve quickly.'}
            </div>
        </div>
    </div>
    """
    
    components.html(html_report, height=1200, scrolling=True)


def render_practice_flow(corpus):
    _, challenge_options, _, orchestrator, _, selector = bootstrap()
    queue_ids = st.session_state.learning_queue
    if not queue_ids:
        return
    
    # Check if user ended journey early
    if st.session_state.journey_ended_early and st.session_state.practice_results:
        with st.container(border=True):
            render_detailed_improvement_report()
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Start New Adaptive Set", type="primary", use_container_width=True, key="early_end_rebuild"):
                    latest = st.session_state.practice_results[list(st.session_state.practice_results.keys())[-1]]
                    if latest:
                        build_learning_queue(latest, selector)
                        st.session_state.active_task = "practice_record"
                        st.session_state.journey_ended_early = False
                        st.session_state.practice_feedback = {
                            "kind": "success",
                            "message": "Loaded a new adaptive set from your latest performance.",
                        }
                        st.rerun()
            with col2:
                if st.button("Restart Journey", use_container_width=True, key="early_end_restart"):
                    reset_journey(challenge_options, orchestrator)
                    st.session_state.journey_ended_early = False
                    st.rerun()
        return
    
    if st.session_state.practice_index >= len(queue_ids):
        cleared = sum(
            1
            for record_id in queue_ids
            if record_id in st.session_state.practice_results and st.session_state.practice_results[record_id].overall_score >= 50
        )
        best_score = max(
            (result.overall_score for result in st.session_state.practice_results.values()),
            default=0.0,
        )
        initial_level = st.session_state.assessment.level if st.session_state.assessment else None
        best_attempt = max(
            st.session_state.practice_results.values(),
            key=lambda result: result.overall_score,
            default=None,
        )
        completion_transition = format_level_transition(initial_level, best_attempt.level if best_attempt else None)
        with st.container(border=True):
            st.markdown('<div class="section-title">Practice Complete</div>', unsafe_allow_html=True)
            
            # Show completion summary with level
            completion_pct = (cleared / len(queue_ids) * 100) if queue_ids else 0
            level_emoji = "🏆" if best_score >= 85 else "⭐" if best_score >= 70 else "🌱"
            
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, rgba(88, 212, 198, 0.15), rgba(246, 183, 60, 0.12));
                    border-radius: 16px;
                    padding: 1.2rem;
                    border: 1px solid rgba(88, 212, 198, 0.3);
                    margin-bottom: 1rem;
                ">
                    <div style="font-size: 0.85rem; color: #b6c2d1; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem;">Session Summary</div>
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <div>
                            <div style="font-size: 1.2rem; color: #f8fafc; margin-bottom: 0.3rem;">
                                {level_emoji} Completed <strong>{cleared}/{len(queue_ids)}</strong> quests
                            </div>
                            <div style="font-size: 0.9rem; color: #b6c2d1;">Best attempt this round: <strong>{best_score}%</strong></div>
                            <div style="font-size: 0.9rem; color: #f8fafc; margin-top: 0.35rem;">
                                Level Progress: <strong>{completion_transition or "n/a"}</strong>
                            </div>
                        </div>
                    </div>
                    <div style="
                        margin-top: 0.8rem;
                        height: 8px;
                        background: rgba(255, 255, 255, 0.1);
                        border-radius: 4px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {completion_pct}%;
                            height: 100%;
                            background: linear-gradient(90deg, #58d4c6, #f6b73c);
                        "></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("Start New Adaptive Set", type="primary", use_container_width=True, key="practice_done_rebuild"):
                    latest = None
                    if st.session_state.practice_history:
                        latest_id = st.session_state.practice_history[-1]["record_id"]
                        latest = st.session_state.practice_results.get(latest_id)
                    latest = latest or st.session_state.assessment
                    if latest:
                        build_learning_queue(latest, selector)
                        st.session_state.active_task = "practice_record"
                        st.session_state.practice_feedback = {
                            "kind": "success",
                            "message": "Loaded a new adaptive set from your latest performance.",
                            "level_transition": completion_transition,
                        }
                        st.rerun()
            with col2:
                if st.button("🏁 End Journey", use_container_width=True, key="practice_done_end_journey"):
                    if st.session_state.practice_results:
                        st.session_state.journey_ended_early = True
                        st.rerun()
                    st.warning("Complete at least one practice tile before ending the journey.")
            with col3:
                if st.button("Restart Journey", use_container_width=True, key="practice_done_restart"):
                    reset_journey(challenge_options, orchestrator)
                    st.rerun()
        return
    current_entry = get_current_practice_entry(corpus)
    with st.container(border=True):
        st.markdown(f'<div class="section-title">Practice Tile {st.session_state.practice_index + 1} of {len(queue_ids)}</div>', unsafe_allow_html=True)
        next_entry = get_entry_by_id(corpus, queue_ids[st.session_state.practice_index + 1]) if st.session_state.practice_index + 1 < len(queue_ids) else None
        if next_entry:
            st.caption(f"Next recommended: {next_entry.devanagari}")
        else:
            st.caption("Final quest in this adaptive set.")
        feedback = st.session_state.practice_feedback
        if feedback:
            if feedback.get("kind") == "success":
                st.success(f"✅ {feedback.get('message', '')}")
            else:
                st.warning(f"🎯 {feedback.get('message', '')}")
            if feedback.get("level_transition"):
                st.info(f"Level Progress: {feedback.get('level_transition')}")
        st.markdown(f"""
        <div class="main-card">
            <div style="font-weight:600;margin-bottom:0.5rem;color:#f3f4f6;">Sanskrit Text</div>
            <div class="verse-display">{current_entry.devanagari}</div>
            <div style="font-weight:600;margin-top:1.2rem;margin-bottom:0.5rem;color:#f3f4f6;">Transliteration</div>
            <div class="slp-display">{current_entry.slp1}</div>
            <div style="font-weight:600;margin-top:1.2rem;margin-bottom:0.5rem;color:#f3f4f6;">Meaning</div>
            <div style="color:#d1d5db;line-height:1.5;">Meaning of the verse will be displayed here based on the tutor's response.</div>
            <div style="font-weight:600;margin-top:1.2rem;margin-bottom:0.5rem;color:#f3f4f6;">Pronunciation Note</div>
            <div style="color:#d1d5db;line-height:1.5;">Pronunciation tips context in the sanskrit languages.</div>
        </div>
        """, unsafe_allow_html=True)
        audio_bytes, mime_type = load_audio_bytes(current_entry.audio_path)
        if audio_bytes:
            st.audio(audio_bytes, format=mime_type)

        existing_result = st.session_state.practice_results.get(current_entry.record_id)
        if existing_result:
            render_attempt_metrics(existing_result)

        recorder = st.audio_input("Record this shloka", key=f"practice_recorder_{current_entry.record_id}") if hasattr(st, "audio_input") else None
        uploaded = st.file_uploader("Or upload your practice attempt", type=["wav", "mp3", "m4a", "ogg"], key=f"practice_uploader_{current_entry.record_id}")
        if st.button("Check Attempt", type="primary", use_container_width=True, key=f"practice_check_{current_entry.record_id}"):
            audio_source = pick_audio_source(recorder, uploaded)
            attempt = assess_audio(audio_source, current_entry, f"practice_{current_entry.record_id}")
            if attempt is None:
                st.stop()
            initial_level = st.session_state.assessment.level if st.session_state.assessment else None
            level_transition = format_level_transition(initial_level, attempt.level)
            st.session_state.practice_results[current_entry.record_id] = attempt
            st.session_state.practice_history.append(
                {"record_id": current_entry.record_id, "overall_score": attempt.overall_score, "mispronunciations": attempt.mispronunciations, "timestamp": attempt.timestamp}
            )
            if attempt.overall_score >= 50:
                if st.session_state.practice_index < len(queue_ids) - 1:
                    st.session_state.practice_index += 1
                    st.session_state.practice_feedback = {
                        "kind": "success",
                        "message": f"Cleared {current_entry.record_id} at {attempt.overall_score}%! You're progressing well. Moved to the next shloka.",
                        "level_transition": level_transition,
                    }
                else:
                    st.session_state.practice_index = len(queue_ids)
                    st.session_state.practice_feedback = {
                        "kind": "success",
                        "message": f"Cleared {current_entry.record_id} at {attempt.overall_score}%! Excellent work—adaptive set complete.",
                        "level_transition": level_transition,
                    }
            else:
                focus = attempt.phoneme_issues[0].message if attempt.phoneme_issues else "Slow down and repeat the verse once more."
                weak_area = attempt.phoneme_issues[0].category if attempt.phoneme_issues else "overall clarity"
                st.session_state.practice_feedback = {
                    "kind": "warning",
                    "message": f"{current_entry.record_id} scored {attempt.overall_score}% (target 50%). Focus on: {weak_area}",
                    "level_transition": level_transition,
                }
            st.rerun()

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Rebuild Queue", use_container_width=True, key=f"rebuild_queue_{current_entry.record_id}"):
                latest = existing_result or st.session_state.assessment
                if latest:
                    build_learning_queue(latest, selector)
                    add_assistant_message("Adaptive queue refreshed from your stored history and current weakness profile.")
                    st.rerun()
        with col2:
            if st.button("🏁 End Journey", use_container_width=True, key="end_journey"):
                if st.session_state.practice_results:
                    st.session_state.journey_ended_early = True
                    st.rerun()
                else:
                    st.warning("Complete at least one practice tile before ending the journey.")
        with col3:
            if st.button("Restart Journey", use_container_width=True, key=f"restart_journey_{current_entry.record_id}"):
                reset_journey(challenge_options, orchestrator)
                st.rerun()


def main():
    init_state()
    inject_styles()
    corpus, challenge_options, _, orchestrator, _, _ = bootstrap()
    selected_entry = get_entry_by_id(corpus, st.session_state.selected_challenge)
    render_sidebar(corpus)
    render_hero()
    render_options_prompt(corpus)
    render_rl_debug_panel()
    st.markdown('<div class="chat-shell">', unsafe_allow_html=True)
    st.markdown("### Doubt Chat")
    st.markdown("Choose in chat, ask doubts, and the current recording task will appear just below this conversation.")
    for turn in st.session_state.messages:
        render_message(turn)
    st.markdown("</div>", unsafe_allow_html=True)
    if st.session_state.assessment and st.session_state.active_task == "practice_record":
        render_assessment_card(st.session_state.assessment)
        render_progress_tracker(corpus)
        render_practice_flow(corpus)
    elif st.session_state.assessment is None and selected_entry is not None:
        render_challenge_flow(selected_entry)
    else:
        render_waiting_card()
    handle_chat_query(corpus, challenge_options, orchestrator)


if __name__ == "__main__":
    main()
