# Design Document: Sanskrit Chanting Tutor

## Overview

The Sanskrit Chanting Tutor is an AI-powered learning application that helps users master Vedic chanting through real-time evaluation, personalized feedback, and adaptive learning paths. The system combines traditional audio analysis techniques with modern machine learning to evaluate pronunciation, metrical patterns (chandas), and pitch accuracy against expert reference recordings.

### Core Capabilities

- **Multi-dimensional Evaluation**: Analyzes pronunciation (phoneme accuracy), chandas (Laghu/Guru patterns), and pitch (F0 contour matching)
- **Adaptive Learning**: Generates personalized learning paths based on skill assessment and performance history
- **Conversational AI Tutoring**: Provides natural language feedback and explanations using Google Gemini API
- **RAG-Enhanced Knowledge**: Retrieves contextual information about shloka meanings, grammar, and sandhi rules
- **Gamification**: Motivates learners through badges, streaks, XP, and achievement unlocks
- **Real-time Feedback**: Offers streaming audio analysis with <200ms latency for advanced users
- **Offline Support**: Functions with locally cached models and reference audio

### Technology Stack

- **Frontend**: Streamlit for interactive web UI
- **LLM**: Google Gemini API for conversational feedback and RAG
- **Audio Processing**: librosa (feature extraction), parselmouth (Praat-based pitch analysis)
- **Alignment**: Montreal Forced Aligner (MFA) for phoneme-level audio-text alignment
- **Vector Database**: ChromaDB for RAG system (shloka meanings, grammar rules)
- **Database**: SQLite for user data, sessions, progress tracking
- **Existing Models**: 
  - `lg_bilstm_text.pt`: Pre-trained BiLSTM for Laghu/Guru classification
  - `anushtup_chandas.py`: AnushtupAnalyzer class for chandas validation
- **RL Framework**: Stable-Baselines3 (for future adaptive teaching strategies)

### Data Assets

- **Reference Audio**: 27 speakers (sp001-sp027) with thousands of MP3 recordings
- **Transcripts**: Devanagari and SLP1 formats in `data/Transcript/`
- **Texts**: Rigveda (RV), Krishna Yajurveda (KS), Upanishads
- **File Structure**: `data/sp{001-027}/*.mp3` with naming pattern `sp{ID}-{NUM}_{TEXT}_{VERSE}.mp3`

## Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "Frontend Layer"
        UI[Streamlit UI]
        TTS[TTS Engine]
    end
    
    subgraph "Application Layer"
        SessionMgr[Session Manager]
        ProgressTracker[Progress Tracker]
        Gamification[Gamification Engine]
    end
    
    subgraph "AI/ML Layer"
        ConvBot[Conversational Bot<br/>Gemini API]
        RAG[RAG System<br/>ChromaDB]
        SkillAssessor[Skill Assessor]
        LearningPath[Learning Path Generator<br/>RL-based]
    end
    
    subgraph "Audio Processing Layer"
        AudioCapture[Audio Capture Module]
        FeatureExtractor[Feature Extractor<br/>librosa + parselmouth]
        Alignment[Alignment Engine<br/>MFA]
    end
    
    subgraph "Evaluation Layer"
        PronEval[Pronunciation Evaluator]
        ChandasEval[Chandas Evaluator<br/>anushtup_chandas.py]
        PitchEval[Pitch Evaluator<br/>DTW]
        ScoreAggregator[Score Aggregator]
    end
    
    subgraph "Data Layer"
        SQLite[(SQLite DB<br/>Users, Sessions, Progress)]
        RefAudio[(Reference Audio<br/>sp001-sp027)]
        Transcripts[(Transcripts<br/>Devanagari/SLP1)]
        VectorDB[(ChromaDB<br/>Shloka Knowledge)]
    end
    
    UI --> SessionMgr
    UI --> AudioCapture
    UI --> TTS
    
    SessionMgr --> ProgressTracker
    SessionMgr --> Gamification
    SessionMgr --> ConvBot
    
    AudioCapture --> FeatureExtractor
    FeatureExtractor --> Alignment
    Alignment --> PronEval
    Alignment --> ChandasEval
    Alignment --> PitchEval
    
    PronEval --> ScoreAggregator
    ChandasEval --> ScoreAggregator
    PitchEval --> ScoreAggregator
    
    ScoreAggregator --> SkillAssessor
    SkillAssessor --> LearningPath
    LearningPath --> SessionMgr
    
    ConvBot --> RAG
    RAG --> VectorDB
    
    ProgressTracker --> SQLite
    Gamification --> SQLite
    SkillAssessor --> SQLite
    
    PronEval --> RefAudio
    ChandasEval --> RefAudio
    PitchEval --> RefAudio
    Alignment --> Transcripts
    RAG --> Transcripts
```

### Component Interaction Flow

1. **Recording Flow**: User records audio → AudioCapture validates quality → FeatureExtractor extracts pitch/duration/energy → Alignment maps to syllables
2. **Evaluation Flow**: Aligned audio → PronEval/ChandasEval/PitchEval compute scores → ScoreAggregator combines → SkillAssessor updates proficiency
3. **Feedback Flow**: Scores → ConvBot generates natural language feedback → RAG retrieves explanations → UI displays with TTS
4. **Learning Flow**: SkillAssessor determines level → LearningPath selects next shloka → SessionMgr presents to user → ProgressTracker logs results

## Components and Interfaces

### 1. Audio Capture Module

**Responsibilities**:
- Record audio from microphone or accept file uploads
- Validate audio quality (SNR, clipping detection)
- Save recordings in WAV format (16kHz minimum)
- Provide real-time volume metering

**Interface**:
```python
class AudioCaptureModule:
    def start_recording(self) -> RecordingSession:
        """Initiate audio recording, return session handle"""
        
    def stop_recording(self, session: RecordingSession) -> AudioFile:
        """Stop recording and return audio file"""
        
    def validate_quality(self, audio: AudioFile) -> QualityReport:
        """Check SNR, clipping, duration"""
        
    def upload_file(self, file_path: str) -> AudioFile:
        """Accept pre-recorded audio file"""
```

**Quality Metrics**:
- SNR threshold: 10dB minimum
- Clipping detection: flag if >1% of samples at max amplitude
- Duration: 1-60 seconds
- Sample rate: 16kHz minimum (resample if higher)

### 2. Feature Extractor

**Responsibilities**:
- Extract pitch (F0) contours using Praat algorithm via parselmouth
- Measure syllable durations
- Compute energy/intensity per frame
- Output structured feature vectors with timestamps

**Interface**:
```python
class FeatureExtractor:
    def extract_pitch(self, audio: AudioFile) -> PitchContour:
        """Extract F0 using Praat algorithm"""
        
    def extract_duration(self, audio: AudioFile, syllable_boundaries: List[Tuple]) -> List[float]:
        """Measure duration for each syllable"""
        
    def extract_energy(self, audio: AudioFile) -> EnergyProfile:
        """Compute RMS energy per frame"""
        
    def extract_all(self, audio: AudioFile) -> FeatureSet:
        """Extract all features in one pass"""
```

**Feature Specifications**:
- Pitch: F0 in Hz, extracted at 10ms intervals using autocorrelation
- Duration: Milliseconds per syllable
- Energy: RMS energy in dB, frame size 25ms, hop 10ms
- Quality flag: Set if pitch tracking confidence <0.6

### 3. Alignment Engine

**Responsibilities**:
- Map audio segments to syllables using Montreal Forced Aligner
- Output syllable boundaries with timestamps
- Support both Devanagari and SLP1 text formats
- Flag low-confidence alignments

**Interface**:
```python
class AlignmentEngine:
    def align(self, audio: AudioFile, text: str, format: TextFormat) -> AlignmentResult:
        """Perform forced alignment"""
        
    def get_syllable_boundaries(self, alignment: AlignmentResult) -> List[SyllableBoundary]:
        """Extract syllable start/end times"""
        
    def get_confidence(self, alignment: AlignmentResult) -> float:
        """Return alignment confidence score"""
```

**Alignment Details**:
- Uses MFA with Sanskrit acoustic model
- Confidence threshold: 0.6 (flag below this)
- Outputs: syllable text, start_time, end_time, confidence
- Fallback: If MFA fails, use energy-based segmentation

### 4. Pronunciation Evaluator

**Responsibilities**:
- Compare user phonemes against reference audio
- Compute pronunciation score per syllable (0-100)
- Identify mispronounced syllables
- Use acoustic similarity metrics (MFCCs, formants)

**Interface**:
```python
class PronunciationEvaluator:
    def evaluate(self, user_audio: AudioFile, reference_audio: AudioFile, 
                 alignment: AlignmentResult) -> PronunciationScore:
        """Compute pronunciation accuracy"""
        
    def identify_errors(self, score: PronunciationScore) -> List[SyllableError]:
        """Find syllables scoring <70"""
        
    def compute_similarity(self, user_features: FeatureSet, 
                          ref_features: FeatureSet) -> float:
        """Acoustic similarity using DTW on MFCCs"""
```

**Scoring Method**:
- Extract MFCCs (13 coefficients) for user and reference
- Compute DTW distance between MFCC sequences per syllable
- Normalize distance to 0-100 scale (lower distance = higher score)
- Threshold: <70 flagged as error

### 5. Chandas Evaluator

**Responsibilities**:
- Extract Laghu/Guru pattern from syllable durations
- Validate against reference chandas pattern using `anushtup_chandas.py`
- Compute chandas score (0-100)
- Support Anushtubh, Gayatri, Trishtubh, Jagati meters

**Interface**:
```python
class ChandasEvaluator:
    def __init__(self):
        self.analyzer = AnushtupAnalyzer()  # From anushtup_chandas.py
        
    def evaluate(self, syllable_durations: List[float], 
                 expected_pattern: str) -> ChandasScore:
        """Validate chandas pattern"""
        
    def extract_lg_pattern(self, durations: List[float]) -> str:
        """Convert durations to L/G pattern"""
        
    def compute_deviation(self, user_pattern: str, 
                         reference_pattern: str) -> float:
        """Calculate pattern mismatch percentage"""
```

**Integration with anushtup_chandas.py**:
- Use `AnushtupAnalyzer.analyze_shloka()` for reference pattern
- Use `Pada.validate_anushtup_rules()` for rule checking
- Extract L/G pattern from user audio durations (threshold: median duration)
- Score: 100 - (deviation_percentage * 5)

### 6. Pitch Evaluator

**Responsibilities**:
- Compare user F0 contour against reference using Dynamic Time Warping
- Compute pitch score (0-100)
- Identify deviations >50 cents
- Visualize pitch contours

**Interface**:
```python
class PitchEvaluator:
    def evaluate(self, user_pitch: PitchContour, 
                 reference_pitch: PitchContour) -> PitchScore:
        """Compute pitch accuracy using DTW"""
        
    def compute_dtw_distance(self, user_f0: np.ndarray, 
                            ref_f0: np.ndarray) -> float:
        """DTW distance between F0 contours"""
        
    def identify_deviations(self, user_f0: np.ndarray, 
                           ref_f0: np.ndarray) -> List[PitchDeviation]:
        """Find deviations >50 cents"""
        
    def visualize(self, user_f0: np.ndarray, 
                 ref_f0: np.ndarray) -> PlotData:
        """Generate comparison plot data"""
```

**Pitch Scoring**:
- Convert F0 to cents relative to reference mean
- Compute DTW distance with Sakoe-Chiba band (10% of sequence length)
- Normalize distance to 0-100 scale
- Deviation threshold: 50 cents (half-semitone)

### 7. Score Aggregator

**Responsibilities**:
- Combine pronunciation, chandas, and pitch scores
- Compute weighted overall score
- Store scores with timestamps

**Interface**:
```python
class ScoreAggregator:
    def aggregate(self, pron_score: float, chandas_score: float, 
                  pitch_score: float) -> OverallScore:
        """Weighted average: 40% pron, 30% chandas, 30% pitch"""
        
    def store_scores(self, session_id: str, scores: OverallScore) -> None:
        """Save to database"""
```

### 8. Skill Assessor

**Responsibilities**:
- Classify user proficiency level (Beginner/Intermediate/Advanced)
- Track performance trends
- Suggest level advancement

**Interface**:
```python
class SkillAssessor:
    def assess_proficiency(self, overall_score: float) -> ProficiencyLevel:
        """Classify: 0-60 Beginner, 61-80 Intermediate, 81-100 Advanced"""
        
    def check_advancement(self, user_id: str) -> Optional[ProficiencyLevel]:
        """Suggest level up if 5 consecutive sessions show improvement"""
        
    def get_weakest_dimension(self, user_id: str) -> EvaluationDimension:
        """Identify lowest-scoring dimension for targeted practice"""
```

### 9. Learning Path Generator

**Responsibilities**:
- Create personalized shloka sequences based on proficiency
- Adapt path based on performance
- Implement reinforcement learning for strategy optimization

**Interface**:
```python
class LearningPathGenerator:
    def generate_path(self, proficiency: ProficiencyLevel, 
                     weak_dimension: EvaluationDimension) -> List[Shloka]:
        """Create ordered shloka sequence"""
        
    def select_next_shloka(self, user_id: str) -> Shloka:
        """Choose next shloka using RL policy"""
        
    def update_rl_model(self, state: RLState, action: RLAction, 
                       reward: float) -> None:
        """Update RL policy after session"""
```

**RL Design**:
- **State**: (proficiency_level, recent_scores[5], weak_dimension, session_count)
- **Actions**: {repeat_current, new_easy, new_medium, new_hard, review_past}
- **Reward**: score_improvement + completion_bonus - frustration_penalty
- **Algorithm**: PPO (Proximal Policy Optimization) from Stable-Baselines3
- **Initial Policy**: Rule-based (Beginner→easy, Advanced→hard)
- **Transition**: Switch to RL after 20 sessions per user

### 10. Conversational Bot

**Responsibilities**:
- Generate natural language feedback using Gemini API
- Explain errors and provide improvement suggestions
- Answer user questions about pronunciation, meaning, grammar

**Interface**:
```python
class ConversationalBot:
    def generate_feedback(self, scores: OverallScore, 
                         errors: List[Error]) -> str:
        """Create personalized feedback message"""
        
    def answer_question(self, question: str, context: ShlokaContext) -> str:
        """Answer user query using RAG"""
        
    def explain_error(self, error: SyllableError) -> str:
        """Provide actionable improvement suggestion"""
```

**Prompt Template**:
```
You are a supportive Sanskrit chanting tutor. The user just practiced a shloka.

Scores:
- Pronunciation: {pron_score}/100
- Chandas: {chandas_score}/100
- Pitch: {pitch_score}/100
- Overall: {overall_score}/100

Errors:
{error_list}

Provide encouraging feedback and specific suggestions for improvement. Use simple language.
```

### 11. RAG System

**Responsibilities**:
- Retrieve shloka meanings, grammar explanations, sandhi rules
- Embed and index knowledge base in ChromaDB
- Provide context for conversational bot

**Interface**:
```python
class RAGSystem:
    def retrieve_meaning(self, shloka_text: str) -> str:
        """Get word-by-word meaning"""
        
    def retrieve_grammar(self, word: str) -> str:
        """Explain grammatical construction"""
        
    def retrieve_sandhi(self, compound: str) -> str:
        """Explain sandhi rule and split"""
        
    def index_knowledge(self, documents: List[Document]) -> None:
        """Embed and store in ChromaDB"""
```

**Knowledge Base Structure**:
- Shloka meanings (source: commentaries, translations)
- Grammar rules (sandhi, samasa, vibhakti)
- Pronunciation guides (phoneme descriptions)
- Cultural context (deity, ritual usage)

### 12. Session Manager

**Responsibilities**:
- Manage learning session lifecycle
- Save and resume sessions
- Coordinate between components

**Interface**:
```python
class SessionManager:
    def start_session(self, user_id: str) -> Session:
        """Initialize new session"""
        
    def resume_session(self, session_id: str) -> Session:
        """Load previous session"""
        
    def save_state(self, session: Session) -> None:
        """Auto-save every 30 seconds"""
        
    def end_session(self, session: Session) -> SessionSummary:
        """Finalize and store results"""
```

### 13. Progress Tracker

**Responsibilities**:
- Store session history
- Generate progress charts
- Track milestones and achievements

**Interface**:
```python
class ProgressTracker:
    def log_session(self, user_id: str, scores: OverallScore) -> None:
        """Record session results"""
        
    def get_trends(self, user_id: str, days: int = 30) -> TrendData:
        """Retrieve score trends"""
        
    def get_statistics(self, user_id: str) -> UserStatistics:
        """Total practice time, shlokas completed, etc."""
```

### 14. Gamification Engine

**Responsibilities**:
- Award badges and achievements
- Maintain streak counters
- Calculate experience points (XP)

**Interface**:
```python
class GamificationEngine:
    def check_achievements(self, user_id: str, score: OverallScore) -> List[Achievement]:
        """Award badges for milestones"""
        
    def update_streak(self, user_id: str) -> int:
        """Increment or reset streak counter"""
        
    def calculate_xp(self, session: Session) -> int:
        """XP = practice_time * score_multiplier"""
```

**Achievement Types**:
- Perfect Chant (score >90)
- Week Warrior (7-day streak)
- Chapter Master (complete full chapter)
- Pronunciation Pro (pronunciation >95 for 10 sessions)
- Rhythm Master (chandas >95 for 10 sessions)

## Data Models

### Database Schema (SQLite)

```sql
-- Users table
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT UNIQUE,
    proficiency_level TEXT CHECK(proficiency_level IN ('Beginner', 'Intermediate', 'Advanced')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    preferences JSON  -- TTS settings, display options
);

-- Sessions table
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    shloka_id TEXT NOT NULL,
    start_time TIMESTAMP NOT NULL,
    end_time TIMESTAMP,
    status TEXT CHECK(status IN ('active', 'completed', 'abandoned')),
    state JSON,  -- Current progress, attempt history
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Scores table
CREATE TABLE scores (
    score_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    shloka_id TEXT NOT NULL,
    pronunciation_score REAL CHECK(pronunciation_score BETWEEN 0 AND 100),
    chandas_score REAL CHECK(chandas_score BETWEEN 0 AND 100),
    pitch_score REAL CHECK(pitch_score BETWEEN 0 AND 100),
    overall_score REAL CHECK(overall_score BETWEEN 0 AND 100),
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Recordings table
CREATE TABLE recordings (
    recording_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    duration_seconds REAL,
    quality_report JSON,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Achievements table
CREATE TABLE achievements (
    achievement_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    achievement_type TEXT NOT NULL,
    achievement_name TEXT NOT NULL,
    earned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSON,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Streaks table
CREATE TABLE streaks (
    user_id TEXT PRIMARY KEY,
    current_streak INTEGER DEFAULT 0,
    longest_streak INTEGER DEFAULT 0,
    last_practice_date DATE,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Learning paths table
CREATE TABLE learning_paths (
    path_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    shloka_sequence JSON,  -- Ordered list of shloka IDs
    current_position INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- RL model states table (for personalization)
CREATE TABLE rl_states (
    state_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    state_vector JSON,
    action_taken TEXT,
    reward REAL,
    next_state_vector JSON,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

-- Shlokas metadata table
CREATE TABLE shlokas (
    shloka_id TEXT PRIMARY KEY,
    text_devanagari TEXT NOT NULL,
    text_slp1 TEXT NOT NULL,
    source_text TEXT,  -- RV, KS, Upanishad
    verse_number TEXT,
    chandas_type TEXT,
    difficulty_level TEXT CHECK(difficulty_level IN ('easy', 'medium', 'hard')),
    reference_audio_paths JSON,  -- List of sp00X file paths
    transcript_path TEXT
);
```

### Vector Database Schema (ChromaDB)

```python
# Collection: shloka_meanings
{
    "id": "shloka_id",
    "embedding": [0.1, 0.2, ...],  # Generated by Gemini embedding API
    "metadata": {
        "shloka_text": "देवनागरी text",
        "word_meanings": "word1: meaning1, word2: meaning2",
        "translation": "Full English translation",
        "source": "Rigveda 1.1.1",
        "commentary": "Traditional commentary excerpt"
    }
}

# Collection: grammar_rules
{
    "id": "rule_id",
    "embedding": [0.1, 0.2, ...],
    "metadata": {
        "rule_type": "sandhi",  # or samasa, vibhakti
        "rule_name": "Visarga sandhi",
        "description": "Explanation of rule",
        "examples": ["example1", "example2"]
    }
}

# Collection: pronunciation_guides
{
    "id": "phoneme_id",
    "embedding": [0.1, 0.2, ...],
    "metadata": {
        "phoneme": "ट",
        "ipa": "ʈ",
        "description": "Retroflex unvoiced stop",
        "articulation": "Tongue tip curled back to palate",
        "common_errors": ["Confused with dental त"]
    }
}
```

### File Structure

```
data/
├── sp001/
│   ├── sp001-000001_RV_01_1-17.mp3
│   ├── sp001-000002_RV_01_1-17.mp3
│   └── ...
├── sp002/
│   └── ...
├── Transcript/
│   ├── Devanagari/
│   │   ├── RV_01.txt
│   │   ├── KS_04.txt
│   │   └── ...
│   └── SLP1/
│       ├── RV_01.txt
│       ├── KS_04.txt
│       └── ...
└── anushtup_reference/  # Created by anushtup_chandas.py
    ├── odd_pada_reference.json
    ├── even_pada_reference.json
    ├── odd_pada_reference.wav
    └── even_pada_reference.wav

user_data/
├── recordings/
│   ├── {user_id}/
│   │   ├── {session_id}_{timestamp}.wav
│   │   └── ...
├── cache/
│   ├── reference_audio_cache/
│   └── model_cache/
└── exports/
    ├── {user_id}_progress_report.pdf
    └── {user_id}_{recording_id}.mp3

models/
├── lg_bilstm_text.pt  # Existing Laghu/Guru classifier
├── mfa_sanskrit/  # Montreal Forced Aligner acoustic model
└── rl_policy/  # Saved RL model checkpoints
    └── {user_id}_policy.pkl
```

### Python Data Classes

```python
from dataclasses import dataclass
from typing import List, Optional, Dict
from enum import Enum

class ProficiencyLevel(Enum):
    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"

class TextFormat(Enum):
    DEVANAGARI = "devanagari"
    SLP1 = "slp1"

class EvaluationDimension(Enum):
    PRONUNCIATION = "pronunciation"
    CHANDAS = "chandas"
    PITCH = "pitch"

@dataclass
class AudioFile:
    path: str
    sample_rate: int
    duration: float
    format: str

@dataclass
class QualityReport:
    snr_db: float
    has_clipping: bool
    clipping_percentage: float
    is_acceptable: bool
    warnings: List[str]

@dataclass
class PitchContour:
    f0_values: List[float]  # Hz
    timestamps: List[float]  # seconds
    confidence: List[float]  # 0-1

@dataclass
class FeatureSet:
    pitch: PitchContour
    durations: List[float]  # per syllable
    energy: List[float]  # RMS per frame
    timestamps: List[float]

@dataclass
class SyllableBoundary:
    syllable_text: str
    start_time: float
    end_time: float
    confidence: float

@dataclass
class AlignmentResult:
    syllables: List[SyllableBoundary]
    overall_confidence: float
    text_format: TextFormat

@dataclass
class SyllableError:
    syllable_text: str
    position: int
    error_type: str  # "pronunciation", "duration", "pitch"
    severity: float  # 0-1
    suggestion: str

@dataclass
class PronunciationScore:
    overall: float  # 0-100
    per_syllable: List[float]
    errors: List[SyllableError]

@dataclass
class ChandasScore:
    overall: float  # 0-100
    user_pattern: str  # "LGLGLGLG"
    reference_pattern: str
    deviation_percentage: float
    errors: List[SyllableError]

@dataclass
class PitchScore:
    overall: float  # 0-100
    dtw_distance: float
    deviations: List[Dict]  # {time, cents_off}
    visualization_data: Dict

@dataclass
class OverallScore:
    pronunciation: float
    chandas: float
    pitch: float
    overall: float  # weighted average
    timestamp: str

@dataclass
class Shloka:
    shloka_id: str
    text_devanagari: str
    text_slp1: str
    source_text: str  # "RV", "KS", etc.
    verse_number: str
    chandas_type: str
    difficulty_level: str
    reference_audio_paths: List[str]

@dataclass
class Session:
    session_id: str
    user_id: str
    shloka: Shloka
    start_time: str
    status: str
    attempts: List[Dict]  # Recording attempts with scores

@dataclass
class RLState:
    proficiency_level: ProficiencyLevel
    recent_scores: List[float]  # Last 5 overall scores
    weak_dimension: EvaluationDimension
    session_count: int

@dataclass
class RLAction(Enum):
    REPEAT_CURRENT = "repeat_current"
    NEW_EASY = "new_easy"
    NEW_MEDIUM = "new_medium"
    NEW_HARD = "new_hard"
    REVIEW_PAST = "review_past"
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Recording Duration Bounds

*For any* recording session, when the user initiates recording, the recording SHALL stop when either the user stops it OR 60 seconds elapse, whichever comes first.

**Validates: Requirements 1.2**

### Property 2: Feature Extraction Completeness

*For any* valid audio file, the Feature_Extractor SHALL extract all required features (pitch contours, syllable durations, energy values) in a structured format with timestamps.

**Validates: Requirements 2.1, 2.2, 2.3, 2.4**

### Property 3: Alignment Output Structure

*For any* audio file and reference text pair, the Alignment_Engine SHALL produce syllable boundaries where each boundary contains syllable text, start timestamp, end timestamp, and confidence score.

**Validates: Requirements 3.1, 3.2**

### Property 4: Pronunciation Evaluation Completeness

*For any* aligned audio, the Pronunciation Evaluator SHALL compute a score for each syllable, compare against reference phonemes, and identify mispronounced syllables with confidence scores.

**Validates: Requirements 4.1, 4.2, 4.3**

### Property 5: Evaluation Score Bounds

*For any* evaluation result, all scores (Pronunciation_Score, Chandas_Score, Pitch_Score, Overall_Score) SHALL be in the range 0-100 inclusive.

**Validates: Requirements 4.4, 5.3, 6.3**

### Property 6: Chandas Pattern Extraction and Comparison

*For any* user audio with syllable durations, the Chandas Evaluator SHALL extract a Laghu-Guru pattern and compare it against the reference chandas pattern to produce a deviation percentage.

**Validates: Requirements 5.1, 5.2**

### Property 7: Pitch Contour Extraction and Comparison

*For any* user audio, the Pitch Evaluator SHALL extract the F0 contour, compare it against reference F0 using Dynamic Time Warping, and compute a distance metric.

**Validates: Requirements 6.1, 6.2**

### Property 8: Pitch Visualization Data Generation

*For any* pitch evaluation result, the Pitch Evaluator SHALL generate visualization data containing both user and reference F0 contours with timestamps.

**Validates: Requirements 6.5**

### Property 9: Overall Score Weighted Average

*For any* set of evaluation scores (pronunciation, chandas, pitch), the Overall_Score SHALL equal the weighted average with weights: 40% pronunciation, 30% chandas, 30% pitch.

**Validates: Requirements 7.1, 7.2**

### Property 10: Score Persistence with Timestamps

*For any* completed evaluation, the system SHALL store the Overall_Score with a timestamp in the database.

**Validates: Requirements 7.4, 13.1**

### Property 11: Proficiency Classification

*For any* overall score, the Skill Assessor SHALL classify proficiency as: Beginner (0-60), Intermediate (61-80), or Advanced (81-100).

**Validates: Requirements 8.1, 8.2**

### Property 12: Multi-Dimensional Skill Assessment

*For any* skill assessment, the Skill Assessor SHALL consider all three evaluation dimensions (pronunciation, chandas, pitch) in determining proficiency level.

**Validates: Requirements 8.3**

### Property 13: Learning Path Difficulty Ordering

*For any* generated learning path, shlokas SHALL be ordered by difficulty level appropriate to the user's proficiency.

**Validates: Requirements 9.1**

### Property 14: Learning Path Weakness Prioritization

*For any* learning path generation, shlokas SHALL be prioritized to address the user's weakest evaluation dimension.

**Validates: Requirements 9.2**

### Property 15: Adaptive Path Modification

*For any* learning session completion, the Learning_Path_Generator SHALL update the user's path based on performance in that session.

**Validates: Requirements 9.5**

### Property 16: Conversational Feedback Generation

*For any* completed evaluation with errors, the Conversational Bot SHALL generate feedback in English that mentions the specific errors identified.

**Validates: Requirements 10.1, 10.2**

### Property 17: Question Answering Capability

*For any* user question about pronunciation, meaning, or grammar, the Conversational Bot SHALL generate a response.

**Validates: Requirements 10.5**

### Property 18: Reference Audio Playback Speed Preservation

*For any* reference audio playback at adjusted speed (0.75x, 1x, 1.25x), the pitch SHALL remain constant (no pitch distortion).

**Validates: Requirements 12.4**

### Property 19: Audio-Text Synchronization

*For any* reference audio playback, the displayed text highlighting SHALL be synchronized with the audio timing within 100ms accuracy.

**Validates: Requirements 12.5**

### Property 20: Statistics Calculation Accuracy

*For any* user, the displayed total practice time SHALL equal the sum of all session durations, and shlokas completed SHALL equal the count of unique shlokas with at least one attempt.

**Validates: Requirements 13.4**

### Property 21: Personal Best Identification

*For any* user's score history, the system SHALL correctly identify and highlight the maximum score achieved for each evaluation dimension.

**Validates: Requirements 13.5**

### Property 22: Streak Counter Accuracy

*For any* user, the streak counter SHALL equal the number of consecutive calendar days with at least one practice session, counting backwards from today.

**Validates: Requirements 14.2**

### Property 23: XP Calculation Formula

*For any* completed session, the XP earned SHALL be calculated as: practice_time_minutes × (overall_score / 100) × 10.

**Validates: Requirements 14.4**

### Property 24: RAG Retrieval Completeness

*For any* shloka explanation request, the RAG System SHALL retrieve and provide: word-by-word meanings, grammatical explanations, sandhi rules, and source text citations.

**Validates: Requirements 15.1, 15.2, 15.3, 15.4, 15.5**

### Property 25: Sandhi Split Display

*For any* shloka with sandhi, when split view is requested, the system SHALL display individual words before combination and highlight the sandhi rules applied at each boundary.

**Validates: Requirements 16.2, 16.3**

### Property 26: Session State Persistence

*For any* active session, the system SHALL save session state (current shloka, attempt history) such that it can be restored after application restart.

**Validates: Requirements 17.1**

### Property 27: User Preference Persistence

*For any* user preference change (TTS settings, display options), the preference SHALL be preserved across application restarts.

**Validates: Requirements 17.4**

### Property 28: Source Text Display

*For any* displayed shloka, the system SHALL show the source text identifier (RV, KS, Upanishad) and verse number.

**Validates: Requirements 18.2**

### Property 29: Tradition-Specific Audio Selection

*For any* shloka from a specific text tradition, the system SHALL use reference audio from that same tradition for evaluation.

**Validates: Requirements 18.4**

### Property 30: Tradition Convention Explanations

*For any* shloka from a specific tradition, when relevant, the system SHALL provide explanations of tradition-specific chanting conventions.

**Validates: Requirements 18.5**

### Property 31: Keyboard Navigation Completeness

*For any* interactive UI element, the element SHALL be accessible via keyboard navigation (tab, arrow keys, enter).

**Validates: Requirements 20.1**

### Property 32: Screen Reader Label Presence

*For any* UI component, the component SHALL have a screen reader compatible label attribute.

**Validates: Requirements 20.2**

### Property 33: Error Logging Without User Exposure

*For any* error that occurs, the system SHALL log the error details to a file but SHALL NOT display technical details to the user.

**Validates: Requirements 22.4**

### Property 34: Session State Preservation During Errors

*For any* recoverable error, the session state (current shloka, attempt history) SHALL remain unchanged after error handling.

**Validates: Requirements 22.5**

### Property 35: Evaluation Performance Requirement

*For any* audio recording under 30 seconds, the Evaluation_Engine SHALL return complete results within 5 seconds of submission.

**Validates: Requirements 23.1**

### Property 36: Feature Extraction Performance

*For any* audio file, the Feature_Extractor SHALL process the audio at real-time speed or faster (processing_time ≤ audio_duration).

**Validates: Requirements 23.4**

### Property 37: Real-Time Feedback Latency

*For any* real-time feedback event (pitch visualization, syllable highlighting, error indication), the latency between audio input and visual feedback SHALL be below 200ms.

**Validates: Requirements 25.5**

### Property 38: Reference Audio Indexing Structure

*For any* reference audio file, the index SHALL contain speaker ID, text ID, and verse number extracted from the filename pattern.

**Validates: Requirements 26.1**

### Property 39: Transcript Validation

*For any* reference audio file in the index, the system SHALL validate that a corresponding transcript entry exists in either Devanagari or SLP1 format.

**Validates: Requirements 26.3**

### Property 40: SNR Calculation

*For any* captured audio, the Audio_Capture_Module SHALL calculate and report the signal-to-noise ratio in decibels.

**Validates: Requirements 27.1**

### Property 41: Export Metadata Inclusion

*For any* exported recording, the exported file metadata SHALL include all evaluation scores (pronunciation, chandas, pitch, overall).

**Validates: Requirements 29.2**

### Property 42: Audio Watermarking

*For any* exported audio file, the file SHALL contain embedded watermark data with user ID and timestamp.

**Validates: Requirements 29.5**

### Property 43: Devanagari Parsing

*For any* valid Devanagari Sanskrit text, the parser SHALL successfully tokenize the text into words and syllables.

**Validates: Requirements 30.1, 30.4**

### Property 44: SLP1 Parsing

*For any* valid SLP1 Sanskrit text, the parser SHALL successfully tokenize the text into words and syllables.

**Validates: Requirements 30.2, 30.4**

### Property 45: Bidirectional Format Conversion

*For any* valid Sanskrit text, converting from Devanagari to SLP1 and back to Devanagari SHALL produce equivalent text, and converting from SLP1 to Devanagari and back to SLP1 SHALL produce equivalent text.

**Validates: Requirements 30.3**

### Property 46: Parsing Round-Trip

*For any* valid Sanskrit text (Devanagari or SLP1), parsing the text to an internal representation, then formatting back to the original format, then parsing again SHALL produce an equivalent internal representation.

**Validates: Requirements 30.5**

### Property 47: RL Model Update Frequency

*For any* completed learning session when RL personalization is enabled, the Learning_Path_Generator SHALL update the RL model with the session's state, action, and reward.

**Validates: Requirements 24.5**

## Error Handling

### Error Categories

1. **Audio Capture Errors**
   - Microphone access denied: Display permission request dialog
   - Recording device unavailable: List available devices, allow selection
   - Audio quality insufficient (SNR <10dB): Warn user, allow retry with suggestions
   - Clipping detected: Suggest reducing gain, allow retry

2. **Processing Errors**
   - Feature extraction failure: Log error, notify user, offer to skip or retry
   - Alignment failure (confidence <0.6): Use fallback energy-based segmentation
   - Model inference error: Fall back to cached results if available, otherwise notify user
   - Timeout (>5 seconds for evaluation): Cancel processing, notify user, offer retry

3. **Data Errors**
   - Missing reference audio: Exclude from shloka selection, log warning
   - Missing transcript: Exclude from shloka selection, log warning
   - Corrupted audio file: Skip file, log error, continue with other files
   - Database connection error: Use in-memory cache, sync when connection restored

4. **Network Errors**
   - Gemini API unavailable: Use cached responses if available, otherwise disable conversational features
   - ChromaDB connection lost: Use local fallback knowledge base
   - Sync failure: Queue changes for retry, notify user of offline mode

### Error Recovery Strategies

**Graceful Degradation**:
- If pronunciation evaluation fails, still provide chandas and pitch scores
- If real-time feedback fails, fall back to post-recording evaluation
- If RAG system unavailable, provide basic pre-cached explanations
- If TTS fails, display text-only feedback

**Retry Logic**:
- Audio capture: Allow unlimited retries with user control
- API calls: 3 retries with exponential backoff (1s, 2s, 4s)
- Database operations: 5 retries with 500ms delay
- File I/O: 3 retries with 1s delay

**State Preservation**:
- Auto-save session state every 30 seconds
- Maintain undo buffer for last 5 actions
- Preserve partial evaluation results even if final aggregation fails
- Cache user preferences in memory and persist asynchronously

**User Communication**:
- Display clear, non-technical error messages
- Provide actionable suggestions (e.g., "Check microphone connection")
- Show progress indicators for long operations
- Allow users to skip problematic content and continue learning

### Logging Strategy

**Log Levels**:
- ERROR: System failures requiring attention (missing files, API errors)
- WARN: Degraded functionality (low audio quality, missing transcripts)
- INFO: Normal operations (session start/end, score calculations)
- DEBUG: Detailed diagnostics (feature values, alignment details)

**Log Content**:
- Timestamp (ISO 8601 format)
- User ID (anonymized hash)
- Session ID
- Component name
- Error message and stack trace (for ERROR level)
- Context data (audio file path, shloka ID, etc.)

**Log Storage**:
- Local file: `logs/sanskrit_tutor_{date}.log`
- Rotation: Daily, keep last 30 days
- Size limit: 100MB per file
- Format: JSON for structured parsing

## Testing Strategy

### Dual Testing Approach

The testing strategy combines unit tests for specific examples and edge cases with property-based tests for universal properties across all inputs. Both approaches are complementary and necessary for comprehensive coverage.

**Unit Testing Focus**:
- Specific examples demonstrating correct behavior
- Edge cases (empty input, boundary values, special characters)
- Error conditions (missing files, invalid formats, network failures)
- Integration points between components
- UI interactions and state transitions

**Property-Based Testing Focus**:
- Universal properties that hold for all inputs
- Comprehensive input coverage through randomization
- Invariants that must be preserved across operations
- Round-trip properties (parse/format, encode/decode)
- Performance requirements across varied inputs

### Property-Based Testing Configuration

**Library Selection**:
- Python: Hypothesis (mature, well-documented, integrates with pytest)
- Test runner: pytest with pytest-hypothesis plugin

**Test Configuration**:
- Minimum 100 iterations per property test (due to randomization)
- Deadline: 5 seconds per test case (prevent infinite loops)
- Shrinking: Enabled (find minimal failing examples)
- Database: Enabled (cache failing examples for regression)

**Property Test Tagging**:
Each property test MUST include a comment referencing the design document property:
```python
# Feature: sanskrit-chanting-tutor, Property 5: Evaluation Score Bounds
@given(st.floats(min_value=-1000, max_value=1000))
def test_scores_within_bounds(raw_score):
    normalized = normalize_score(raw_score)
    assert 0 <= normalized <= 100
```

### Unit Test Coverage

**Audio Capture Module**:
- Test recording at 16kHz sample rate
- Test 60-second timeout
- Test WAV format output
- Test SNR calculation with known audio
- Test clipping detection with saturated audio
- Test microphone and file upload paths

**Feature Extractor**:
- Test pitch extraction on synthetic tones
- Test duration measurement on segmented audio
- Test energy calculation on known waveforms
- Test quality flag on noisy audio
- Test structured output format

**Alignment Engine**:
- Test alignment with perfect pronunciation
- Test alignment with mispronunciations
- Test confidence scoring
- Test Devanagari and SLP1 input formats
- Test fallback segmentation when MFA fails

**Evaluation Engines**:
- Test pronunciation scoring with known phoneme errors
- Test chandas pattern extraction from duration sequences
- Test pitch DTW distance calculation
- Test score aggregation with known weights
- Test error identification thresholds

**Skill Assessor**:
- Test proficiency classification at boundary scores (60, 61, 80, 81)
- Test advancement suggestion after 5 improving sessions
- Test weak dimension identification

**Learning Path Generator**:
- Test difficulty ordering for each proficiency level
- Test weakness prioritization
- Test path adaptation after sessions
- Test RL state/action/reward calculation

**Conversational Bot**:
- Test feedback generation with various error types
- Test question answering with sample queries
- Test prompt template rendering

**RAG System**:
- Test retrieval with known shloka queries
- Test embedding generation
- Test context ranking
- Test citation extraction

**Session Manager**:
- Test session creation and resumption
- Test auto-save timing
- Test state serialization/deserialization

**Progress Tracker**:
- Test score logging
- Test trend calculation over date ranges
- Test statistics aggregation

**Gamification Engine**:
- Test badge awarding at thresholds
- Test streak calculation across dates
- Test XP calculation formula
- Test achievement unlocking

### Property-Based Test Examples

**Property 5: Evaluation Score Bounds**
```python
# Feature: sanskrit-chanting-tutor, Property 5: Evaluation Score Bounds
@given(
    pron=st.floats(allow_nan=False, allow_infinity=False),
    chandas=st.floats(allow_nan=False, allow_infinity=False),
    pitch=st.floats(allow_nan=False, allow_infinity=False)
)
def test_all_scores_bounded(pron, chandas, pitch):
    """All evaluation scores must be in range 0-100"""
    scores = evaluate_audio(mock_audio, pron, chandas, pitch)
    assert 0 <= scores.pronunciation <= 100
    assert 0 <= scores.chandas <= 100
    assert 0 <= scores.pitch <= 100
    assert 0 <= scores.overall <= 100
```

**Property 9: Overall Score Weighted Average**
```python
# Feature: sanskrit-chanting-tutor, Property 9: Overall Score Weighted Average
@given(
    pron=st.floats(min_value=0, max_value=100),
    chandas=st.floats(min_value=0, max_value=100),
    pitch=st.floats(min_value=0, max_value=100)
)
def test_overall_score_weighted_average(pron, chandas, pitch):
    """Overall score must equal weighted average: 40% pron, 30% chandas, 30% pitch"""
    expected = 0.4 * pron + 0.3 * chandas + 0.3 * pitch
    actual = compute_overall_score(pron, chandas, pitch)
    assert abs(actual - expected) < 0.01  # Allow small floating point error
```

**Property 22: Streak Counter Accuracy**
```python
# Feature: sanskrit-chanting-tutor, Property 22: Streak Counter Accuracy
@given(st.lists(st.dates(), min_size=0, max_size=100))
def test_streak_counter_consecutive_days(practice_dates):
    """Streak must equal consecutive days counting backwards from today"""
    practice_dates = sorted(set(practice_dates), reverse=True)
    expected_streak = calculate_expected_streak(practice_dates, date.today())
    actual_streak = compute_streak(practice_dates)
    assert actual_streak == expected_streak
```

**Property 46: Parsing Round-Trip**
```python
# Feature: sanskrit-chanting-tutor, Property 46: Parsing Round-Trip
@given(st.text(alphabet=DEVANAGARI_CHARS, min_size=1, max_size=200))
def test_devanagari_parse_format_roundtrip(text):
    """Parsing then formatting then parsing must produce equivalent result"""
    parsed1 = parse_sanskrit(text, format=TextFormat.DEVANAGARI)
    formatted = format_sanskrit(parsed1, format=TextFormat.DEVANAGARI)
    parsed2 = parse_sanskrit(formatted, format=TextFormat.DEVANAGARI)
    assert parsed1 == parsed2
```

**Property 35: Evaluation Performance Requirement**
```python
# Feature: sanskrit-chanting-tutor, Property 35: Evaluation Performance Requirement
@given(st.floats(min_value=1.0, max_value=30.0))
def test_evaluation_performance(duration_seconds):
    """Evaluation must complete within 5 seconds for audio under 30 seconds"""
    audio = generate_test_audio(duration_seconds)
    start_time = time.time()
    result = evaluate_audio(audio)
    elapsed = time.time() - start_time
    assert elapsed < 5.0
```

### Integration Testing

**End-to-End Flows**:
1. Complete learning session: Record → Evaluate → Feedback → Next shloka
2. Progress tracking: Multiple sessions → Statistics → Charts
3. Offline mode: Disable network → Record → Evaluate → Re-enable → Sync
4. Error recovery: Simulate failure → Retry → Success

**Component Integration**:
- Audio Capture → Feature Extractor → Alignment Engine
- Evaluation Engines → Score Aggregator → Skill Assessor
- Conversational Bot → RAG System → ChromaDB
- Session Manager → Progress Tracker → SQLite

### Performance Testing

**Benchmarks**:
- UI launch time: <2 seconds
- Audio evaluation: <5 seconds for 30-second recordings
- Reference audio load: <1 second
- Feature extraction: Real-time or faster
- Real-time feedback latency: <200ms

**Load Testing**:
- 1000 sessions per user (database performance)
- 100 concurrent evaluations (if multi-user)
- 10,000 reference audio files (indexing performance)

### Accessibility Testing

**Manual Testing Required**:
- Screen reader compatibility (NVDA, JAWS)
- Keyboard-only navigation
- High-contrast mode visibility
- Font size adjustment readability
- Audio-only mode completeness

**Automated Checks**:
- ARIA label presence
- Keyboard focus indicators
- Color contrast ratios
- Tab order correctness

### Test Data

**Synthetic Audio**:
- Pure tones at known frequencies (pitch testing)
- Silence (quality validation)
- White noise (SNR testing)
- Clipped waveforms (clipping detection)

**Real Audio Samples**:
- Subset of reference audio (sp001-sp005)
- User recordings with known errors
- Various audio qualities (clean, noisy, clipped)

**Text Samples**:
- Common shlokas in Devanagari and SLP1
- Edge cases (conjuncts, special characters)
- Invalid input (empty, malformed)

**Database Fixtures**:
- Users at each proficiency level
- Sessions with various score patterns
- Complete and incomplete learning paths
- Achievement and streak data

### Continuous Integration

**CI Pipeline**:
1. Lint code (flake8, black)
2. Type check (mypy)
3. Run unit tests (pytest)
4. Run property tests (pytest with Hypothesis)
5. Check coverage (>80% target)
6. Build documentation
7. Run integration tests
8. Performance benchmarks

**Test Execution Time**:
- Unit tests: <2 minutes
- Property tests: <10 minutes (100 iterations each)
- Integration tests: <5 minutes
- Total CI time: <20 minutes

