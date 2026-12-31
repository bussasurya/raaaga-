# Requirements Document

## Introduction

This document specifies requirements for a Sanskrit chanting learning application that combines voice coaching, AI-powered tutoring, and gamified progression. The system evaluates user chanting against reference recordings, provides personalized feedback, and adapts learning paths based on performance. The application uses existing audio reference data (Rigveda, Krishna Yajurveda, Upanishads) with transcripts in Devanagari and SLP1 formats.

## Glossary

- **Application**: The Sanskrit chanting learning system
- **User**: A learner using the application to improve Sanskrit chanting skills
- **Reference_Audio**: Expert chanting recordings stored in the data/sp001-sp005 directories
- **Shloka**: A verse or stanza in Sanskrit poetry
- **Chandas**: The metrical pattern of Sanskrit verse (Laghu/Guru syllable patterns)
- **Laghu**: A light/short syllable in Sanskrit prosody
- **Guru**: A heavy/long syllable in Sanskrit prosody
- **Audio_Capture_Module**: Component that records user voice input
- **Feature_Extractor**: Component that extracts acoustic features (pitch, duration, energy) from audio
- **Alignment_Engine**: Component that maps audio segments to syllables/phonemes
- **Evaluation_Engine**: Component that scores pronunciation, chandas, and pitch accuracy
- **Skill_Assessor**: Component that classifies user proficiency level
- **Learning_Path_Generator**: Component that creates personalized lesson sequences
- **Conversational_Bot**: AI component that provides natural language feedback and explanations
- **TTS_Engine**: Text-to-speech component for English explanations
- **Pronunciation_Score**: Numerical rating of phoneme accuracy (0-100)
- **Chandas_Score**: Numerical rating of metrical pattern accuracy (0-100)
- **Pitch_Score**: Numerical rating of F0 contour accuracy (0-100)
- **Overall_Score**: Composite performance metric combining all evaluation dimensions
- **Proficiency_Level**: User skill classification (Beginner/Intermediate/Advanced)
- **Learning_Session**: A single interaction cycle of teaching, practice, and feedback
- **RAG_System**: Retrieval-Augmented Generation system for shloka meanings and grammar
- **Sandhi**: Sanskrit phonological rules for combining words
- **SLP1**: Sanskrit Library Phonetic encoding scheme
- **F0_Contour**: Fundamental frequency pattern over time (pitch trajectory)

## Requirements

### Requirement 1: Audio Capture

**User Story:** As a user, I want to record my chanting, so that the system can evaluate my pronunciation and technique.

#### Acceptance Criteria

1. THE Audio_Capture_Module SHALL capture audio input at a minimum sample rate of 16kHz
2. WHEN the user initiates recording, THE Audio_Capture_Module SHALL record audio until the user stops recording or 60 seconds elapse
3. THE Audio_Capture_Module SHALL save recorded audio in WAV format
4. IF recording fails, THEN THE Audio_Capture_Module SHALL display an error message and allow retry
5. THE Audio_Capture_Module SHALL support both microphone input and file upload

### Requirement 2: Feature Extraction

**User Story:** As a developer, I want to extract acoustic features from audio, so that the system can analyze chanting quality.

#### Acceptance Criteria

1. WHEN audio is provided, THE Feature_Extractor SHALL extract pitch (F0) contours using the Praat algorithm
2. WHEN audio is provided, THE Feature_Extractor SHALL extract syllable duration measurements
3. WHEN audio is provided, THE Feature_Extractor SHALL extract energy/intensity values per frame
4. THE Feature_Extractor SHALL output features in a structured format with timestamps
5. IF audio quality is insufficient, THEN THE Feature_Extractor SHALL return a quality warning flag

### Requirement 3: Audio-Text Alignment

**User Story:** As a developer, I want to align audio segments to syllables, so that the system can evaluate pronunciation at the phoneme level.

#### Acceptance Criteria

1. WHEN user audio and reference text are provided, THE Alignment_Engine SHALL map audio segments to syllables
2. THE Alignment_Engine SHALL output syllable boundaries with start and end timestamps
3. THE Alignment_Engine SHALL use Montreal Forced Aligner or equivalent algorithm
4. IF alignment confidence is below 0.6, THEN THE Alignment_Engine SHALL flag the segment as uncertain
5. THE Alignment_Engine SHALL support both Devanagari and SLP1 text formats

### Requirement 4: Pronunciation Evaluation

**User Story:** As a user, I want to receive pronunciation feedback, so that I can improve my Sanskrit phoneme accuracy.

#### Acceptance Criteria

1. WHEN aligned audio is provided, THE Evaluation_Engine SHALL compute a Pronunciation_Score for each syllable
2. THE Evaluation_Engine SHALL compare user phonemes against Reference_Audio phonemes
3. THE Evaluation_Engine SHALL identify mispronounced syllables with confidence scores
4. THE Evaluation_Engine SHALL output Pronunciation_Score in the range 0-100
5. THE Evaluation_Engine SHALL highlight syllables scoring below 70 as needing improvement

### Requirement 5: Chandas Validation

**User Story:** As a user, I want to know if my chanting follows the correct metrical pattern, so that I can maintain proper rhythm.

#### Acceptance Criteria

1. WHEN user audio is analyzed, THE Evaluation_Engine SHALL extract the Laghu-Guru pattern from syllable durations
2. THE Evaluation_Engine SHALL compare the extracted pattern against the reference Chandas pattern
3. THE Evaluation_Engine SHALL compute a Chandas_Score in the range 0-100
4. IF the pattern deviates by more than 20%, THEN THE Evaluation_Engine SHALL flag specific syllables with incorrect duration
5. THE Evaluation_Engine SHALL support common chandas types (Anushtubh, Gayatri, Trishtubh, Jagati)

### Requirement 6: Pitch Analysis

**User Story:** As a user, I want feedback on my pitch accuracy, so that I can match the traditional chanting melody.

#### Acceptance Criteria

1. WHEN user audio is analyzed, THE Evaluation_Engine SHALL extract the F0_Contour
2. THE Evaluation_Engine SHALL compare user F0_Contour against Reference_Audio F0_Contour using Dynamic Time Warping
3. THE Evaluation_Engine SHALL compute a Pitch_Score in the range 0-100
4. THE Evaluation_Engine SHALL identify pitch deviations exceeding 50 cents (half-semitone)
5. THE Evaluation_Engine SHALL visualize pitch contours for user comparison

### Requirement 7: Overall Performance Scoring

**User Story:** As a user, I want a single performance score, so that I can track my overall progress.

#### Acceptance Criteria

1. WHEN all evaluation metrics are computed, THE Evaluation_Engine SHALL calculate Overall_Score as a weighted average
2. THE Evaluation_Engine SHALL weight Pronunciation_Score at 40%, Chandas_Score at 30%, and Pitch_Score at 30%
3. THE Evaluation_Engine SHALL display Overall_Score prominently in the user interface
4. THE Evaluation_Engine SHALL store Overall_Score with timestamp for progress tracking
5. WHEN Overall_Score exceeds 85, THE Application SHALL display a congratulatory message

### Requirement 8: Skill Assessment

**User Story:** As a user, I want the system to assess my skill level, so that I receive appropriate learning content.

#### Acceptance Criteria

1. WHEN a user completes an initial assessment shloka, THE Skill_Assessor SHALL classify the user into a Proficiency_Level
2. THE Skill_Assessor SHALL use Overall_Score thresholds: Beginner (0-60), Intermediate (61-80), Advanced (81-100)
3. THE Skill_Assessor SHALL consider pronunciation, chandas, and pitch performance in classification
4. THE Skill_Assessor SHALL allow manual proficiency override by the user
5. WHEN proficiency improves consistently over 5 sessions, THE Skill_Assessor SHALL suggest level advancement

### Requirement 9: Learning Path Generation

**User Story:** As a user, I want a personalized learning path, so that I progress efficiently based on my skill level and weaknesses.

#### Acceptance Criteria

1. WHEN Proficiency_Level is determined, THE Learning_Path_Generator SHALL create a sequence of shlokas ordered by difficulty
2. THE Learning_Path_Generator SHALL prioritize shlokas that address the user's weakest evaluation dimension
3. WHERE the user is a Beginner, THE Learning_Path_Generator SHALL select shlokas with simple chandas patterns
4. WHERE the user is Advanced, THE Learning_Path_Generator SHALL include complex multi-verse passages
5. THE Learning_Path_Generator SHALL adapt the path after each Learning_Session based on performance

### Requirement 10: Conversational Feedback

**User Story:** As a user, I want natural language feedback, so that I understand what to improve and how.

#### Acceptance Criteria

1. WHEN evaluation is complete, THE Conversational_Bot SHALL generate personalized feedback in English
2. THE Conversational_Bot SHALL explain specific errors (e.g., "The syllable 'ga' was pronounced too short")
3. THE Conversational_Bot SHALL provide actionable improvement suggestions
4. THE Conversational_Bot SHALL use an encouraging and supportive tone
5. THE Conversational_Bot SHALL answer user questions about pronunciation, meaning, and grammar

### Requirement 11: Text-to-Speech for Instructions

**User Story:** As a user, I want to hear spoken instructions, so that I can learn without reading extensive text.

#### Acceptance Criteria

1. WHEN the application starts, THE TTS_Engine SHALL speak a welcome message in English
2. WHEN a new shloka is presented, THE TTS_Engine SHALL speak the instructions for the exercise
3. THE TTS_Engine SHALL use a clear, natural-sounding voice
4. THE Application SHALL provide a toggle to enable/disable TTS output
5. THE TTS_Engine SHALL support playback speed adjustment (0.75x, 1x, 1.25x)

### Requirement 12: Reference Audio Playback

**User Story:** As a user, I want to hear expert chanting, so that I can learn the correct pronunciation and melody.

#### Acceptance Criteria

1. WHEN a shloka is presented, THE Application SHALL provide a "Play Reference" button
2. WHEN the user clicks "Play Reference", THE Application SHALL play the corresponding Reference_Audio
3. THE Application SHALL allow repeated playback of Reference_Audio
4. THE Application SHALL support playback speed adjustment without pitch distortion
5. THE Application SHALL display the text synchronized with audio playback

### Requirement 13: Progress Tracking

**User Story:** As a user, I want to see my progress over time, so that I stay motivated and identify improvement areas.

#### Acceptance Criteria

1. THE Application SHALL store Overall_Score for each Learning_Session with timestamp
2. THE Application SHALL display a progress chart showing score trends over the last 30 days
3. THE Application SHALL show separate trend lines for Pronunciation_Score, Chandas_Score, and Pitch_Score
4. THE Application SHALL display total practice time and number of shlokas completed
5. THE Application SHALL highlight personal best scores and achievement milestones

### Requirement 14: Gamification Elements

**User Story:** As a user, I want gamified elements, so that learning remains engaging and fun.

#### Acceptance Criteria

1. WHEN a user achieves Overall_Score above 90, THE Application SHALL award a "Perfect Chant" badge
2. THE Application SHALL maintain a streak counter for consecutive days of practice
3. THE Application SHALL unlock new shloka collections when proficiency thresholds are met
4. THE Application SHALL display experience points (XP) earned based on practice time and scores
5. WHERE the user completes a full chapter, THE Application SHALL award a special achievement

### Requirement 15: RAG-Based Explanations

**User Story:** As a user, I want detailed explanations of shloka meanings and grammar, so that I understand what I'm chanting.

#### Acceptance Criteria

1. WHEN a user requests explanation, THE RAG_System SHALL retrieve relevant context about the shloka
2. THE RAG_System SHALL provide word-by-word meaning in English
3. THE RAG_System SHALL explain grammatical constructions and Sandhi rules
4. THE RAG_System SHALL cite source texts (Rigveda, Yajurveda, Upanishads)
5. THE RAG_System SHALL answer follow-up questions about philosophical context

### Requirement 16: Sandhi Analysis

**User Story:** As a user, I want to understand word boundaries in continuous chanting, so that I can recognize individual words.

#### Acceptance Criteria

1. WHEN a shloka is displayed, THE Application SHALL provide a "Show Sandhi Split" option
2. WHEN sandhi split is requested, THE Application SHALL display individual words before combination
3. THE Application SHALL highlight the sandhi rules applied at each word boundary
4. THE Application SHALL support toggling between continuous and split views
5. THE Application SHALL explain the sandhi transformation in simple terms

### Requirement 17: Session Management

**User Story:** As a user, I want to save and resume sessions, so that I can practice at my own pace.

#### Acceptance Criteria

1. THE Application SHALL save session state including current shloka and attempt history
2. WHEN a user returns, THE Application SHALL offer to resume the previous session
3. THE Application SHALL allow users to start a new session at any time
4. THE Application SHALL preserve user preferences (TTS settings, display options) across sessions
5. THE Application SHALL auto-save progress every 30 seconds during active practice

### Requirement 18: Multi-Text Support

**User Story:** As a user, I want to practice different Vedic texts, so that I can learn diverse chanting traditions.

#### Acceptance Criteria

1. THE Application SHALL support shlokas from Rigveda (RV), Krishna Yajurveda (KS), and Upanishads
2. THE Application SHALL display the source text identifier for each shloka
3. THE Application SHALL allow users to filter learning paths by text tradition
4. THE Application SHALL use tradition-specific Reference_Audio for each text
5. THE Application SHALL explain tradition-specific chanting conventions when relevant

### Requirement 19: Offline Capability

**User Story:** As a user, I want to practice offline, so that I can learn without internet connectivity.

#### Acceptance Criteria

1. WHERE internet is unavailable, THE Application SHALL function with locally cached Reference_Audio
2. WHERE internet is unavailable, THE Application SHALL provide evaluation using local models
3. THE Application SHALL sync progress data when connectivity is restored
4. THE Application SHALL indicate offline mode status in the user interface
5. THE Application SHALL pre-download essential resources during initial setup

### Requirement 20: Accessibility Features

**User Story:** As a user with visual impairments, I want accessible navigation, so that I can use the application effectively.

#### Acceptance Criteria

1. THE Application SHALL support keyboard navigation for all interactive elements
2. THE Application SHALL provide screen reader compatible labels for all UI components
3. THE Application SHALL offer high-contrast display mode
4. THE Application SHALL allow font size adjustment from 12pt to 24pt
5. THE Application SHALL provide audio-only mode where all feedback is spoken

### Requirement 21: Data Privacy

**User Story:** As a user, I want my practice data to remain private, so that I feel comfortable learning.

#### Acceptance Criteria

1. THE Application SHALL store all user data locally by default
2. WHERE cloud sync is enabled, THE Application SHALL encrypt user audio recordings
3. THE Application SHALL not share user performance data with third parties
4. THE Application SHALL provide a data export function in standard formats
5. THE Application SHALL allow users to delete all personal data permanently

### Requirement 22: Error Recovery

**User Story:** As a user, I want the system to handle errors gracefully, so that technical issues don't disrupt my learning.

#### Acceptance Criteria

1. IF audio processing fails, THEN THE Application SHALL display a clear error message and suggest solutions
2. IF the Evaluation_Engine cannot score audio, THEN THE Application SHALL allow the user to retry or skip
3. IF Reference_Audio is missing, THEN THE Application SHALL notify the user and offer alternative shlokas
4. THE Application SHALL log errors for debugging without exposing technical details to users
5. THE Application SHALL maintain session state even after recoverable errors

### Requirement 23: Performance Requirements

**User Story:** As a user, I want fast feedback, so that my learning flow is not interrupted.

#### Acceptance Criteria

1. WHEN audio is submitted, THE Evaluation_Engine SHALL return results within 5 seconds for recordings under 30 seconds
2. THE Application SHALL display the user interface within 2 seconds of launch
3. THE Application SHALL load Reference_Audio within 1 second of playback request
4. THE Feature_Extractor SHALL process audio in real-time or faster (1x speed minimum)
5. THE Application SHALL support concurrent processing of audio analysis and UI updates

### Requirement 24: Reinforcement Learning Personalization

**User Story:** As a user, I want the system to learn my preferences, so that teaching strategies improve over time.

#### Acceptance Criteria

1. WHERE RL personalization is enabled, THE Learning_Path_Generator SHALL use a reinforcement learning model
2. THE Learning_Path_Generator SHALL define state as user Proficiency_Level and recent scores
3. THE Learning_Path_Generator SHALL define actions as teaching strategy choices (repetition, new content, review)
4. THE Learning_Path_Generator SHALL define reward as score improvement between sessions
5. THE Learning_Path_Generator SHALL update the RL model after each Learning_Session

### Requirement 25: Real-Time Feedback Mode

**User Story:** As an advanced user, I want real-time feedback during chanting, so that I can correct mistakes immediately.

#### Acceptance Criteria

1. WHERE real-time mode is enabled, THE Application SHALL process audio in streaming fashion
2. WHILE the user is chanting, THE Application SHALL display live pitch visualization
3. WHILE the user is chanting, THE Application SHALL highlight syllables as they are spoken
4. IF pronunciation error is detected, THEN THE Application SHALL provide immediate visual indicator
5. THE Application SHALL maintain latency below 200ms for real-time feedback

### Requirement 26: Reference Data Management

**User Story:** As a developer, I want to manage reference audio efficiently, so that the system scales to large datasets.

#### Acceptance Criteria

1. THE Application SHALL index Reference_Audio files by speaker ID, text ID, and verse number
2. THE Application SHALL load transcripts from both Devanagari and SLP1 formats
3. THE Application SHALL validate that each Reference_Audio has a corresponding transcript entry
4. IF transcript is missing, THEN THE Application SHALL log a warning and exclude that audio from selection
5. THE Application SHALL support adding new Reference_Audio without code changes

### Requirement 27: Audio Quality Validation

**User Story:** As a user, I want to know if my recording quality is sufficient, so that I can improve my setup if needed.

#### Acceptance Criteria

1. WHEN audio is captured, THE Audio_Capture_Module SHALL check signal-to-noise ratio (SNR)
2. IF SNR is below 10dB, THEN THE Audio_Capture_Module SHALL warn the user about background noise
3. IF audio clipping is detected, THEN THE Audio_Capture_Module SHALL suggest reducing microphone gain
4. THE Audio_Capture_Module SHALL display a real-time volume meter during recording
5. THE Audio_Capture_Module SHALL recommend optimal recording distance (15-30cm from microphone)

### Requirement 28: Comparative Visualization

**User Story:** As a user, I want to see visual comparisons, so that I can understand my deviations from the reference.

#### Acceptance Criteria

1. WHEN evaluation is complete, THE Application SHALL display user and reference waveforms side-by-side
2. THE Application SHALL overlay user and reference F0_Contours on the same plot
3. THE Application SHALL use color coding to highlight deviations (green: good, yellow: minor, red: major)
4. THE Application SHALL allow zooming into specific syllables for detailed comparison
5. THE Application SHALL display syllable duration bars for chandas comparison

### Requirement 29: Export and Sharing

**User Story:** As a user, I want to export my recordings, so that I can share progress with teachers or peers.

#### Acceptance Criteria

1. THE Application SHALL provide an export function for user recordings in MP3 format
2. THE Application SHALL include evaluation scores in exported metadata
3. THE Application SHALL generate a shareable progress report in PDF format
4. WHERE the user consents, THE Application SHALL allow sharing recordings via URL
5. THE Application SHALL watermark exported audio with user ID and timestamp

### Requirement 30: Parsing and Formatting

**User Story:** As a developer, I want to parse Sanskrit text reliably, so that the system handles various input formats.

#### Acceptance Criteria

1. WHEN Sanskrit text is provided, THE Application SHALL parse Devanagari script correctly
2. WHEN Sanskrit text is provided, THE Application SHALL parse SLP1 transliteration correctly
3. THE Application SHALL convert between Devanagari and SLP1 formats bidirectionally
4. THE Application SHALL tokenize text into words and syllables
5. FOR ALL valid Sanskrit text, parsing then formatting then parsing SHALL produce equivalent output (round-trip property)
