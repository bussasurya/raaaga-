# Implementation Plan: Sanskrit Chanting Tutor

## Overview

This implementation plan builds a Streamlit-based Sanskrit chanting tutor that integrates existing code (anushtup_chandas.py, lg_bilstm_text.pt) with new audio processing, evaluation, and AI tutoring capabilities. The approach follows an MVP-first strategy: start with core audio capture and evaluation, then layer on advanced features like RAG, gamification, and RL-based learning paths.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create Python package structure with modules: audio, evaluation, learning, ui, data
  - Set up requirements.txt with core dependencies: streamlit, librosa, parselmouth, google-generativeai, chromadb, sqlite3, stable-baselines3, hypothesis (testing)
  - Create configuration file for API keys and paths
  - Initialize SQLite database with schema from design document
  - _Requirements: 26.1, 26.2, 26.3_

- [x] 2. Implement data models and database layer
  - [x] 2.1 Create Python dataclasses for all data models
    - Implement dataclasses from design: AudioFile, QualityReport, PitchContour, FeatureSet, SyllableBoundary, AlignmentResult, SyllableError, PronunciationScore, ChandasScore, PitchScore, OverallScore, Shloka, Session, RLState
    - Add JSON serialization methods for database storage
    - _Requirements: 17.1, 17.4, 13.1_


  - [ ]* 2.2 Write property test for data model serialization
    - **Property 46: Parsing Round-Trip**
    - **Validates: Requirements 30.5**
    - Test that serializing to JSON and deserializing produces equivalent objects
    - _Requirements: 30.5_

  - [x] 2.3 Implement database access layer
    - Create DatabaseManager class with methods for CRUD operations on all tables
    - Implement connection pooling and error handling
    - Add methods: create_user, save_session, log_score, get_user_progress, save_achievement
    - _Requirements: 13.1, 17.1, 21.1_

  - [ ]* 2.4 Write unit tests for database operations
    - Test user creation, session management, score logging
    - Test error handling for connection failures
    - _Requirements: 13.1, 17.1_

- [x] 3. Implement audio capture module
  - [x] 3.1 Create AudioCaptureModule class
    - Implement start_recording() and stop_recording() methods using sounddevice library
    - Add 60-second timeout mechanism
    - Save recordings in WAV format at 16kHz sample rate
    - Support file upload as alternative to recording
    - _Requirements: 1.1, 1.2, 1.3, 1.5_

  - [x] 3.2 Implement audio quality validation
    - Add validate_quality() method to compute SNR
    - Implement clipping detection (check if >1% samples at max amplitude)
    - Add real-time volume metering during recording
    - Return QualityReport with warnings
    - _Requirements: 27.1, 27.2, 27.3, 27.4_


  - [ ]* 3.3 Write property test for recording duration bounds
    - **Property 1: Recording Duration Bounds**
    - **Validates: Requirements 1.2**
    - Test that recordings never exceed 60 seconds
    - _Requirements: 1.2_

  - [ ]* 3.4 Write unit tests for audio capture
    - Test recording at 16kHz sample rate
    - Test WAV format output
    - Test SNR calculation with synthetic audio
    - Test clipping detection
    - _Requirements: 1.1, 1.3, 27.1, 27.2_

- [ ] 4. Checkpoint - Verify audio capture works
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement feature extraction module
  - [x] 5.1 Create FeatureExtractor class
    - Implement extract_pitch() using parselmouth (Praat algorithm)
    - Implement extract_duration() to measure syllable durations
    - Implement extract_energy() using librosa for RMS energy
    - Implement extract_all() to run all extractions in one pass
    - Return FeatureSet with timestamps
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [ ]* 5.2 Write property test for feature extraction completeness
    - **Property 2: Feature Extraction Completeness**
    - **Validates: Requirements 2.1, 2.2, 2.3, 2.4**
    - Test that all required features are extracted for any valid audio
    - _Requirements: 2.1, 2.2, 2.3, 2.4_


  - [ ]* 5.3 Write unit tests for feature extraction
    - Test pitch extraction on synthetic tones
    - Test duration measurement on segmented audio
    - Test energy calculation on known waveforms
    - _Requirements: 2.1, 2.2, 2.3_

- [x] 6. Implement alignment engine
  - [x] 6.1 Create AlignmentEngine class with MFA integration
    - Implement align() method using Montreal Forced Aligner
    - Add get_syllable_boundaries() to extract timestamps
    - Support both Devanagari and SLP1 text formats
    - Implement confidence scoring and flagging (<0.6 threshold)
    - Add fallback energy-based segmentation when MFA fails
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

  - [ ]* 6.2 Write property test for alignment output structure
    - **Property 3: Alignment Output Structure**
    - **Validates: Requirements 3.1, 3.2**
    - Test that alignment always produces syllable boundaries with required fields
    - _Requirements: 3.1, 3.2_

  - [ ]* 6.3 Write unit tests for alignment
    - Test alignment with perfect pronunciation
    - Test alignment with mispronunciations
    - Test Devanagari and SLP1 input formats
    - Test fallback segmentation
    - _Requirements: 3.1, 3.2, 3.5_

- [x] 7. Integrate existing chandas analyzer
  - [x] 7.1 Wrap anushtup_chandas.py for evaluation pipeline
    - Import AnushtupAnalyzer from anushtup_chandas.py
    - Create adapter methods to convert FeatureSet durations to L/G pattern
    - Use AnushtupAnalyzer.analyze_shloka() for reference pattern
    - Use Pada.validate_anushtup_rules() for validation
    - _Requirements: 5.1, 5.2_


  - [x] 7.2 Implement ChandasEvaluator class
    - Create evaluate() method that uses AnushtupAnalyzer
    - Implement extract_lg_pattern() from syllable durations (threshold: median)
    - Implement compute_deviation() to calculate pattern mismatch percentage
    - Return ChandasScore with overall score, patterns, and errors
    - Score formula: 100 - (deviation_percentage * 5)
    - _Requirements: 5.1, 5.2, 5.3_

  - [ ]* 7.3 Write property test for chandas pattern extraction
    - **Property 6: Chandas Pattern Extraction and Comparison**
    - **Validates: Requirements 5.1, 5.2**
    - Test that L/G pattern is extracted and compared for any duration sequence
    - _Requirements: 5.1, 5.2_

  - [ ]* 7.4 Write unit tests for chandas evaluation
    - Test L/G pattern extraction from known durations
    - Test deviation calculation
    - Test score computation
    - _Requirements: 5.1, 5.2, 5.3_

- [x] 8. Implement pronunciation evaluator
  - [x] 8.1 Create PronunciationEvaluator class
    - Implement evaluate() method using MFCC-based similarity
    - Extract 13 MFCCs using librosa for user and reference audio
    - Compute DTW distance between MFCC sequences per syllable
    - Normalize distance to 0-100 scale (lower distance = higher score)
    - Implement identify_errors() to flag syllables scoring <70
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [ ]* 8.2 Write property test for pronunciation evaluation completeness
    - **Property 4: Pronunciation Evaluation Completeness**
    - **Validates: Requirements 4.1, 4.2, 4.3**
    - Test that scores are computed for all syllables
    - _Requirements: 4.1, 4.2, 4.3_


  - [ ]* 8.3 Write unit tests for pronunciation evaluation
    - Test MFCC extraction
    - Test DTW distance calculation
    - Test error identification at <70 threshold
    - _Requirements: 4.1, 4.2, 4.5_

- [x] 9. Implement pitch evaluator
  - [x] 9.1 Create PitchEvaluator class
    - Implement evaluate() method using DTW on F0 contours
    - Convert F0 to cents relative to reference mean
    - Compute DTW distance with Sakoe-Chiba band (10% of sequence length)
    - Normalize distance to 0-100 scale
    - Implement identify_deviations() to find deviations >50 cents
    - Implement visualize() to generate plot data for UI
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [ ]* 9.2 Write property test for pitch contour extraction
    - **Property 7: Pitch Contour Extraction and Comparison**
    - **Validates: Requirements 6.1, 6.2**
    - Test that F0 is extracted and DTW distance computed for any audio
    - _Requirements: 6.1, 6.2_

  - [ ]* 9.3 Write unit tests for pitch evaluation
    - Test F0 extraction on synthetic tones
    - Test DTW distance calculation
    - Test deviation identification at >50 cents
    - Test visualization data generation
    - _Requirements: 6.1, 6.2, 6.4, 6.5_

- [x] 10. Implement score aggregator
  - [x] 10.1 Create ScoreAggregator class
    - Implement aggregate() method with weighted average: 40% pronunciation, 30% chandas, 30% pitch
    - Implement store_scores() to save to database with timestamps
    - _Requirements: 7.1, 7.2, 7.4_


  - [ ]* 10.2 Write property test for evaluation score bounds
    - **Property 5: Evaluation Score Bounds**
    - **Validates: Requirements 4.4, 5.3, 6.3**
    - Test that all scores are in range 0-100 for any input
    - _Requirements: 4.4, 5.3, 6.3_

  - [ ]* 10.3 Write property test for overall score weighted average
    - **Property 9: Overall Score Weighted Average**
    - **Validates: Requirements 7.1, 7.2**
    - Test that overall score equals 0.4*pron + 0.3*chandas + 0.3*pitch
    - _Requirements: 7.1, 7.2_

  - [ ]* 10.4 Write unit tests for score aggregation
    - Test weighted average calculation
    - Test score persistence with timestamps
    - _Requirements: 7.1, 7.2, 7.4_

- [x] 11. Checkpoint - Verify core evaluation pipeline works
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 12. Implement reference data management
  - [x] 12.1 Create ReferenceDataManager class
    - Implement indexing of MP3 files from data/sp001-sp027 directories
    - Parse filename pattern: sp{ID}-{NUM}_{TEXT}_{VERSE}.mp3
    - Extract speaker ID, text ID, verse number from filenames
    - Load transcripts from data/Transcript/Devanagari and data/Transcript/SLP1
    - Validate that each audio file has corresponding transcript
    - _Requirements: 26.1, 26.2, 26.3, 26.4_

  - [ ]* 12.2 Write property test for reference audio indexing
    - **Property 38: Reference Audio Indexing Structure**
    - **Validates: Requirements 26.1**
    - Test that index contains speaker ID, text ID, verse number for all files
    - _Requirements: 26.1_


  - [ ]* 12.3 Write unit tests for reference data management
    - Test filename parsing
    - Test transcript loading
    - Test validation of audio-transcript pairs
    - _Requirements: 26.1, 26.2, 26.3_

- [x] 13. Implement shloka metadata and selection
  - [x] 13.1 Create ShlokaManager class
    - Populate shlokas table in database with metadata from reference data
    - Implement get_shloka_by_id() and get_shlokas_by_difficulty()
    - Implement select_reference_audio() to choose appropriate speaker
    - Support filtering by source text (RV, KS, Upanishad)
    - _Requirements: 18.1, 18.2, 18.3, 18.4_

  - [ ]* 13.2 Write unit tests for shloka management
    - Test shloka retrieval by ID and difficulty
    - Test filtering by source text
    - Test reference audio selection
    - _Requirements: 18.1, 18.2, 18.3_

- [x] 14. Implement skill assessor
  - [x] 14.1 Create SkillAssessor class
    - Implement assess_proficiency() with thresholds: Beginner (0-60), Intermediate (61-80), Advanced (81-100)
    - Implement check_advancement() to suggest level up after 5 consecutive improving sessions
    - Implement get_weakest_dimension() to identify lowest-scoring dimension
    - _Requirements: 8.1, 8.2, 8.3, 8.5_

  - [ ]* 14.2 Write property test for proficiency classification
    - **Property 11: Proficiency Classification**
    - **Validates: Requirements 8.1, 8.2**
    - Test that classification is correct for any score
    - _Requirements: 8.1, 8.2_


  - [ ]* 14.3 Write unit tests for skill assessment
    - Test proficiency classification at boundary scores
    - Test advancement suggestion logic
    - Test weak dimension identification
    - _Requirements: 8.1, 8.2, 8.5_

- [x] 15. Implement learning path generator (rule-based MVP)
  - [x] 15.1 Create LearningPathGenerator class with rule-based strategy
    - Implement generate_path() to create shloka sequences by difficulty
    - Implement select_next_shloka() using rules: Beginner→easy, Intermediate→medium, Advanced→hard
    - Prioritize shlokas addressing user's weakest dimension
    - Implement path adaptation after each session
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [ ]* 15.2 Write property test for learning path difficulty ordering
    - **Property 13: Learning Path Difficulty Ordering**
    - **Validates: Requirements 9.1**
    - Test that shlokas are ordered by difficulty for any proficiency level
    - _Requirements: 9.1_

  - [ ]* 15.3 Write unit tests for learning path generation
    - Test difficulty ordering for each proficiency level
    - Test weakness prioritization
    - Test path adaptation
    - _Requirements: 9.1, 9.2, 9.5_

- [x] 16. Implement session manager
  - [x] 16.1 Create SessionManager class
    - Implement start_session() to initialize new session
    - Implement resume_session() to load previous session
    - Implement save_state() with auto-save every 30 seconds
    - Implement end_session() to finalize and store results
    - Coordinate between AudioCapture, Evaluation, and SkillAssessor
    - _Requirements: 17.1, 17.2, 17.3, 17.5_


  - [ ]* 16.2 Write property test for session state persistence
    - **Property 26: Session State Persistence**
    - **Validates: Requirements 17.1**
    - Test that session state can be restored after save
    - _Requirements: 17.1_

  - [ ]* 16.3 Write unit tests for session management
    - Test session creation and resumption
    - Test auto-save timing
    - Test state serialization
    - _Requirements: 17.1, 17.2, 17.5_

- [x] 17. Implement progress tracker
  - [x] 17.1 Create ProgressTracker class
    - Implement log_session() to record session results
    - Implement get_trends() to retrieve score trends over date ranges
    - Implement get_statistics() for total practice time and shlokas completed
    - Generate data for progress charts
    - _Requirements: 13.1, 13.2, 13.3, 13.4_

  - [ ]* 17.2 Write property test for statistics calculation
    - **Property 20: Statistics Calculation Accuracy**
    - **Validates: Requirements 13.4**
    - Test that total practice time equals sum of session durations
    - _Requirements: 13.4_

  - [ ]* 17.3 Write unit tests for progress tracking
    - Test session logging
    - Test trend calculation
    - Test statistics aggregation
    - _Requirements: 13.1, 13.2, 13.4_

- [x] 18. Implement gamification engine
  - [x] 18.1 Create GamificationEngine class
    - Implement check_achievements() to award badges at milestones
    - Implement update_streak() to maintain consecutive day counter
    - Implement calculate_xp() with formula: practice_time_minutes * (overall_score / 100) * 10
    - Define achievement types: Perfect Chant (>90), Week Warrior (7-day streak), Chapter Master, etc.
    - _Requirements: 14.1, 14.2, 14.3, 14.4, 14.5_


  - [ ]* 18.2 Write property test for streak counter accuracy
    - **Property 22: Streak Counter Accuracy**
    - **Validates: Requirements 14.2**
    - Test that streak equals consecutive days counting backwards from today
    - _Requirements: 14.2_

  - [ ]* 18.3 Write property test for XP calculation formula
    - **Property 23: XP Calculation Formula**
    - **Validates: Requirements 14.4**
    - Test that XP equals practice_time * (score/100) * 10
    - _Requirements: 14.4_

  - [ ]* 18.4 Write unit tests for gamification
    - Test badge awarding at thresholds
    - Test streak calculation
    - Test achievement unlocking
    - _Requirements: 14.1, 14.2, 14.4_

- [x] 19. Checkpoint - Verify learning and progress systems work
  - Ensure all tests pass, ask the user if questions arise.

- [x] 20. Implement RAG system with ChromaDB
  - [x] 20.1 Set up ChromaDB collections
    - Create collections: shloka_meanings, grammar_rules, pronunciation_guides
    - Define metadata schemas for each collection
    - _Requirements: 15.1, 15.2, 15.3_

  - [x] 20.2 Create RAGSystem class
    - Implement index_knowledge() to embed and store documents using Gemini embedding API
    - Implement retrieve_meaning() to get word-by-word meanings
    - Implement retrieve_grammar() to explain grammatical constructions
    - Implement retrieve_sandhi() to explain sandhi rules
    - Use ChromaDB query API with similarity search
    - _Requirements: 15.1, 15.2, 15.3, 15.4_


  - [ ]* 20.3 Write property test for RAG retrieval completeness
    - **Property 24: RAG Retrieval Completeness**
    - **Validates: Requirements 15.1, 15.2, 15.3, 15.4, 15.5**
    - Test that all required information is retrieved for any shloka
    - _Requirements: 15.1, 15.2, 15.3, 15.4_

  - [ ]* 20.4 Write unit tests for RAG system
    - Test embedding generation
    - Test retrieval with known queries
    - Test context ranking
    - _Requirements: 15.1, 15.2, 15.3_

- [x] 21. Implement conversational bot with Gemini API
  - [x] 21.1 Create ConversationalBot class
    - Implement generate_feedback() using Gemini API with prompt template
    - Implement answer_question() with RAG context integration
    - Implement explain_error() for specific syllable errors
    - Use encouraging and supportive tone in prompts
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

  - [ ]* 21.2 Write property test for conversational feedback generation
    - **Property 16: Conversational Feedback Generation**
    - **Validates: Requirements 10.1, 10.2**
    - Test that feedback is generated for any evaluation with errors
    - _Requirements: 10.1, 10.2_

  - [ ]* 21.3 Write unit tests for conversational bot
    - Test feedback generation with various error types
    - Test question answering with sample queries
    - Test prompt template rendering
    - _Requirements: 10.1, 10.2, 10.5_

- [x] 22. Implement sandhi analysis
  - [x] 22.1 Create SandhiAnalyzer class
    - Implement split_sandhi() to display individual words before combination
    - Implement identify_rules() to highlight sandhi rules at word boundaries
    - Implement explain_transformation() to provide simple explanations
    - _Requirements: 16.1, 16.2, 16.3, 16.5_


  - [ ]* 22.2 Write unit tests for sandhi analysis
    - Test sandhi splitting
    - Test rule identification
    - Test transformation explanations
    - _Requirements: 16.2, 16.3, 16.5_

- [x] 23. Implement text parsing and formatting
  - [x] 23.1 Create SanskritTextParser class
    - Implement parse_devanagari() to tokenize Devanagari text into words and syllables
    - Implement parse_slp1() to tokenize SLP1 text
    - Implement convert_devanagari_to_slp1() and convert_slp1_to_devanagari()
    - _Requirements: 30.1, 30.2, 30.3, 30.4_

  - [x] 23.2 Write property test for bidirectional format conversion
    - **Property 45: Bidirectional Format Conversion**
    - **Validates: Requirements 30.3**
    - Test that Devanagari→SLP1→Devanagari produces equivalent text
    - _Requirements: 30.3_

  - [ ]* 23.3 Write property test for parsing round-trip
    - **Property 46: Parsing Round-Trip**
    - **Validates: Requirements 30.5**
    - Test that parse→format→parse produces equivalent representation
    - _Requirements: 30.5_

  - [ ]* 23.4 Write unit tests for text parsing
    - Test Devanagari parsing
    - Test SLP1 parsing
    - Test format conversion
    - _Requirements: 30.1, 30.2, 30.3_

- [x] 24. Build Streamlit UI - Introduction and setup
  - [x] 24.1 Create main Streamlit app structure
    - Set up app.py with page navigation: Introduction, Recording, Evaluation Dashboard, Feedback, Progress
    - Implement welcome screen with TTS introduction
    - Add user profile creation/selection
    - Add settings panel for TTS, display options, proficiency override
    - _Requirements: 11.1, 11.4, 17.4, 20.1, 20.3, 20.4_


  - [x] 24.2 Implement TTS engine integration
    - Integrate text-to-speech library (gTTS or pyttsx3)
    - Add playback speed adjustment (0.75x, 1x, 1.25x)
    - Add enable/disable toggle
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

  - [ ]* 24.3 Write unit tests for UI components
    - Test page navigation
    - Test TTS integration
    - Test settings persistence
    - _Requirements: 11.4, 17.4_

- [x] 25. Build Streamlit UI - Recording page
  - [x] 25.1 Create recording interface
    - Add shloka display with Devanagari text
    - Add "Play Reference" button with audio playback
    - Add "Record" and "Stop" buttons connected to AudioCaptureModule
    - Add real-time volume meter during recording
    - Add file upload option
    - Display quality warnings after recording
    - _Requirements: 1.2, 1.5, 12.1, 12.2, 27.4, 27.5_

  - [x] 25.2 Implement reference audio playback with synchronization
    - Add playback speed adjustment without pitch distortion (librosa time_stretch)
    - Implement text highlighting synchronized with audio timing
    - _Requirements: 12.3, 12.4, 12.5_

  - [ ]* 25.3 Write property test for audio-text synchronization
    - **Property 19: Audio-Text Synchronization**
    - **Validates: Requirements 12.5**
    - Test that text highlighting is within 100ms of audio timing
    - _Requirements: 12.5_

- [x] 26. Build Streamlit UI - Evaluation dashboard
  - [x] 26.1 Create evaluation results display
    - Show overall score prominently with congratulatory message if >85
    - Display separate scores for pronunciation, chandas, pitch
    - Show identified errors with syllable highlighting
    - _Requirements: 4.5, 5.4, 6.4, 7.3, 7.5_


  - [x] 26.2 Implement comparative visualizations
    - Display user and reference waveforms side-by-side
    - Overlay user and reference F0 contours with color coding (green/yellow/red)
    - Show syllable duration bars for chandas comparison
    - Add zoom functionality for detailed comparison
    - _Requirements: 28.1, 28.2, 28.3, 28.4, 28.5_

  - [ ]* 26.3 Write unit tests for visualization components
    - Test waveform display
    - Test pitch contour overlay
    - Test color coding logic
    - _Requirements: 28.1, 28.2, 28.3_

- [x] 27. Build Streamlit UI - Feedback page
  - [x] 27.1 Create feedback display
    - Show conversational feedback from Gemini API
    - Display specific error explanations with improvement suggestions
    - Add "Ask Question" input for user queries
    - Show sandhi split view with toggle
    - Display shloka meaning and grammar explanations from RAG
    - _Requirements: 10.1, 10.2, 10.3, 10.5, 15.2, 15.3, 16.1, 16.4_

  - [ ]* 27.2 Write unit tests for feedback display
    - Test feedback rendering
    - Test question input handling
    - Test sandhi split toggle
    - _Requirements: 10.1, 16.4_

- [x] 28. Build Streamlit UI - Progress page
  - [x] 28.1 Create progress tracking display
    - Show progress charts with score trends over last 30 days
    - Display separate trend lines for pronunciation, chandas, pitch
    - Show total practice time and shlokas completed
    - Highlight personal best scores
    - Display achievements and badges
    - Show current streak and longest streak
    - Display XP and level
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 14.1, 14.2, 14.4_


  - [ ]* 28.2 Write unit tests for progress display
    - Test chart generation
    - Test statistics display
    - Test achievement rendering
    - _Requirements: 13.2, 13.4, 14.1_

- [ ] 29. Checkpoint - Verify complete UI flow works
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 30. Implement error handling and recovery
  - [ ] 30.1 Add error handling across all components
    - Implement graceful degradation for evaluation failures
    - Add retry logic for API calls (3 retries with exponential backoff)
    - Add retry logic for database operations (5 retries with 500ms delay)
    - Preserve session state during recoverable errors
    - Display clear, non-technical error messages to users
    - _Requirements: 22.1, 22.2, 22.3, 22.4, 22.5_

  - [ ]* 30.2 Write property test for session state preservation during errors
    - **Property 34: Session State Preservation During Errors**
    - **Validates: Requirements 22.5**
    - Test that session state remains unchanged after recoverable errors
    - _Requirements: 22.5_

  - [ ]* 30.3 Write unit tests for error handling
    - Test audio processing failure recovery
    - Test missing reference audio handling
    - Test API failure fallback
    - Test database connection error handling
    - _Requirements: 22.1, 22.2, 22.3_

- [ ] 31. Implement logging system
  - [ ] 31.1 Set up structured logging
    - Configure logging with levels: ERROR, WARN, INFO, DEBUG
    - Create log files in logs/ directory with daily rotation
    - Log errors without exposing technical details to users
    - Include timestamp, user ID (anonymized), session ID, component name in logs
    - _Requirements: 22.4_


  - [ ]* 31.2 Write property test for error logging without user exposure
    - **Property 33: Error Logging Without User Exposure**
    - **Validates: Requirements 22.4**
    - Test that errors are logged but technical details not shown to user
    - _Requirements: 22.4_

- [ ] 32. Implement offline capability
  - [ ] 32.1 Add offline mode support
    - Cache reference audio locally
    - Use local models when internet unavailable
    - Implement sync mechanism for progress data when connectivity restored
    - Display offline mode indicator in UI
    - Pre-download essential resources during initial setup
    - _Requirements: 19.1, 19.2, 19.3, 19.4, 19.5_

  - [ ]* 32.2 Write unit tests for offline mode
    - Test local cache usage
    - Test sync mechanism
    - Test offline indicator
    - _Requirements: 19.1, 19.2, 19.3_

- [ ] 33. Implement data privacy and export features
  - [ ] 33.1 Add data privacy controls
    - Store all user data locally by default
    - Implement encryption for cloud sync (if enabled)
    - Add data export function in JSON/CSV formats
    - Add permanent data deletion function
    - _Requirements: 21.1, 21.2, 21.3, 21.4, 21.5_

  - [ ] 33.2 Implement recording export and sharing
    - Add export function for recordings in MP3 format
    - Include evaluation scores in exported metadata
    - Generate shareable progress report in PDF format
    - Add watermarking with user ID and timestamp
    - _Requirements: 29.1, 29.2, 29.3, 29.5_


  - [ ]* 33.3 Write property test for export metadata inclusion
    - **Property 41: Export Metadata Inclusion**
    - **Validates: Requirements 29.2**
    - Test that exported files contain all evaluation scores
    - _Requirements: 29.2_

  - [ ]* 33.4 Write unit tests for data privacy and export
    - Test local storage
    - Test data export formats
    - Test data deletion
    - Test recording export with metadata
    - _Requirements: 21.1, 21.4, 21.5, 29.1, 29.2_

- [ ] 34. Implement performance optimizations
  - [ ] 34.1 Optimize evaluation pipeline
    - Ensure evaluation completes within 5 seconds for <30 second recordings
    - Ensure feature extraction processes at real-time speed or faster
    - Optimize UI launch time to <2 seconds
    - Optimize reference audio loading to <1 second
    - _Requirements: 23.1, 23.2, 23.3, 23.4_

  - [ ]* 34.2 Write property test for evaluation performance
    - **Property 35: Evaluation Performance Requirement**
    - **Validates: Requirements 23.1**
    - Test that evaluation completes within 5 seconds for any audio <30 seconds
    - _Requirements: 23.1_

  - [ ]* 34.3 Write property test for feature extraction performance
    - **Property 36: Feature Extraction Performance**
    - **Validates: Requirements 23.4**
    - Test that processing time ≤ audio duration
    - _Requirements: 23.4_

- [ ] 35. Implement accessibility features
  - [ ] 35.1 Add accessibility support
    - Implement keyboard navigation for all interactive elements
    - Add screen reader compatible labels (ARIA attributes)
    - Add high-contrast display mode
    - Add font size adjustment (12pt to 24pt)
    - Implement audio-only mode where all feedback is spoken
    - _Requirements: 20.1, 20.2, 20.3, 20.4, 20.5_


  - [ ]* 35.2 Write property test for keyboard navigation completeness
    - **Property 31: Keyboard Navigation Completeness**
    - **Validates: Requirements 20.1**
    - Test that all interactive elements are keyboard accessible
    - _Requirements: 20.1_

  - [ ]* 35.3 Write property test for screen reader label presence
    - **Property 32: Screen Reader Label Presence**
    - **Validates: Requirements 20.2**
    - Test that all UI components have screen reader labels
    - _Requirements: 20.2_

- [ ] 36. Checkpoint - Verify production readiness
  - Ensure all tests pass, ask the user if questions arise.

- [x] 37. Implement advanced feature: Real-time feedback mode (optional)
  - [x] 37.1 Create real-time processing pipeline
    - Implement streaming audio processing
    - Add live pitch visualization during chanting
    - Add syllable highlighting as user speaks
    - Add immediate visual indicators for pronunciation errors
    - Maintain latency below 200ms
    - _Requirements: 25.1, 25.2, 25.3, 25.4, 25.5_

  - [ ]* 37.2 Write property test for real-time feedback latency
    - **Property 37: Real-Time Feedback Latency**
    - **Validates: Requirements 25.5**
    - Test that latency is below 200ms for any feedback event
    - _Requirements: 25.5_

  - [ ]* 37.3 Write unit tests for real-time mode
    - Test streaming audio processing
    - Test live visualization
    - Test syllable highlighting timing
    - _Requirements: 25.1, 25.2, 25.3_

- [x] 38. Implement advanced feature: RL-based learning path (optional)
  - [x] 38.1 Create RL model for personalized teaching
    - Define RL state: (proficiency_level, recent_scores[5], weak_dimension, session_count)
    - Define RL actions: {repeat_current, new_easy, new_medium, new_hard, review_past}
    - Define reward: score_improvement + completion_bonus - frustration_penalty
    - Implement PPO algorithm using Stable-Baselines3
    - Update model after each session
    - Start with rule-based policy, transition to RL after 20 sessions per user
    - _Requirements: 24.1, 24.2, 24.3, 24.4, 24.5_


  - [ ]* 38.2 Write property test for RL model update frequency
    - **Property 47: RL Model Update Frequency**
    - **Validates: Requirements 24.5**
    - Test that model is updated after each session when RL enabled
    - _Requirements: 24.5_

  - [ ]* 38.3 Write unit tests for RL personalization
    - Test state/action/reward calculation
    - Test model update logic
    - Test transition from rule-based to RL
    - _Requirements: 24.2, 24.3, 24.4, 24.5_

- [ ] 39. Integration testing and end-to-end validation
  - [ ] 39.1 Run complete end-to-end tests
    - Test complete learning session flow: Record → Evaluate → Feedback → Next shloka
    - Test progress tracking across multiple sessions
    - Test offline mode: Disable network → Record → Evaluate → Re-enable → Sync
    - Test error recovery: Simulate failures → Retry → Success
    - _Requirements: 1.1-30.5 (comprehensive)_

  - [ ]* 39.2 Run integration tests for component interactions
    - Test Audio Capture → Feature Extractor → Alignment Engine
    - Test Evaluation Engines → Score Aggregator → Skill Assessor
    - Test Conversational Bot → RAG System → ChromaDB
    - Test Session Manager → Progress Tracker → SQLite
    - _Requirements: 1.1-30.5 (comprehensive)_

- [ ] 40. Performance benchmarking and optimization
  - [ ] 40.1 Run performance benchmarks
    - Benchmark UI launch time (target: <2 seconds)
    - Benchmark audio evaluation (target: <5 seconds for 30-second recordings)
    - Benchmark reference audio load (target: <1 second)
    - Benchmark feature extraction (target: real-time or faster)
    - Benchmark real-time feedback latency (target: <200ms)
    - _Requirements: 23.1, 23.2, 23.3, 23.4, 25.5_

  - [ ] 40.2 Optimize performance bottlenecks
    - Profile code to identify slow components
    - Optimize database queries
    - Add caching for frequently accessed data
    - Parallelize independent processing steps
    - _Requirements: 23.1, 23.2, 23.3, 23.4_


- [ ] 41. Documentation and deployment preparation
  - [ ] 41.1 Create user documentation
    - Write README with installation instructions
    - Document system requirements and dependencies
    - Create user guide with screenshots
    - Document API key setup for Gemini API
    - _Requirements: 1.1-30.5 (comprehensive)_

  - [ ] 41.2 Create developer documentation
    - Document code architecture and component interactions
    - Document database schema and data models
    - Document testing strategy and how to run tests
    - Document configuration options
    - _Requirements: 1.1-30.5 (comprehensive)_

  - [ ] 41.3 Prepare deployment package
    - Create requirements.txt with pinned versions
    - Create setup script for initial database and ChromaDB setup
    - Create script to download and index reference audio
    - Test installation on clean environment
    - _Requirements: 19.5, 26.1, 26.2_

- [ ] 42. Final checkpoint - Production readiness verification
  - Ensure all tests pass, ask the user if questions arise.
  - Verify all core features work end-to-end
  - Verify performance meets requirements
  - Verify accessibility features work
  - Verify error handling is robust

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation at key milestones
- Property tests validate universal correctness properties (minimum 100 iterations each)
- Unit tests validate specific examples and edge cases
- Integration tests verify component interactions
- The implementation uses Python throughout, matching the design document
- Existing code (anushtup_chandas.py, lg_bilstm_text.pt) is integrated in tasks 7.1-7.4
- Advanced features (real-time feedback, RL personalization) are optional and can be implemented after MVP
- All context documents (requirements, design, tasks) are available during implementation
