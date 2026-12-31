# Voice-Based Sanskrit Learning System with Mispronunciation Detection and LLM Feedback

Group No : 2

Group Members

Roll Number

Name

AM.SC.U4CSE23212

B Pravallika

AM.SC.U4CSE23213

Bussa Surya

AM.SC.U4CSE23222

Harshitha dandamudi

AM.SC.U4CSE23265

T.heshaja

1. Problem Statement

Traditional Sanskrit learning methods often rely on human guidance or rule-based tools, which may not provide personalized, real-time, and corrective feedback to learners. There is a need for an interactive and automated system that can assess Sanskrit shloka recitation and guide learners toward correct pronunciation in a self-paced manner. This project develops a learner-centric Sanskrit voice tutor that analyzes a learner’s recitation, identifies common word- and phoneme-level mismatches, and provides structured feedback. The system combines speech recognition, reference-based pronunciation comparison, phoneme alignment, and LLM-assisted guidance to support Sanskrit recitation practice.

The current implementation is a practical prototype built as a Streamlit application. It allows a learner to choose a Sanskrit shloka, record the recitation, compare the spoken output against the reference text, and receive a contextual assessment with suggestions for improvement. It is designed as a self-paced practice tool rather than as a fully deployed production tutoring system.

2. Project Overview

The system functions as an AI-assisted Sanskrit chanting coach and practice tracker. A learner selects a Sanskrit shloka and records the recitation through the application. The recorded audio is processed by the configured speech-recognition backend to obtain a transcript or phoneme-level output. The assessment engine compares the learner’s output with the reference text associated with the selected shloka, identifies pronunciation and word-level issues, calculates assessment measures, and generates personalized feedback. The system also maintains learner history so that practice can be adapted to the learner’s weak areas.

The implemented project is a lightweight but functional version of this vision. It uses a Streamlit interface, local Wav2Vec2 or Groq Whisper for transcription, reference text comparison, adaptive shloka selection, and a Gemini-based conversational tutor. The repository contains the application logic, assessment pipeline, metadata handling, and historical tracking modules needed for the learning workflow.

3. System Workflow

1. The learner selects a Sanskrit shloka or practice challenge from the available corpus.

2. The learner records the shloka through the application’s microphone interface or uploads an audio file.

3. The recorded audio is passed to the configured speech-recognition system.

4. The speech-recognition component produces a text-level or phoneme-level transcription.

5. The reference Sanskrit text for the selected shloka is obtained from the corpus and compared with the learner’s transcript.

6. The assessment engine compares the learner’s recognized output with the reference.

7. Expected phoneme representations can be generated from the Sanskrit reference text for phoneme-level comparison.

8. The system calculates pronunciation similarity, word matching, confidence, and metrical consistency measures.

9. The learner receives structured feedback highlighting likely pronunciation issues and improvement areas.

10. The learner’s results are stored in the progress history and may be used to select subsequent practice material.

11. The tutor component can provide additional assistance related to meaning, grammar, pronunciation, and practice strategies.

4. Objectives

Develop an interactive voice-based environment for Sanskrit shloka recitation practice.

Recognize and analyze learner speech using suitable Sanskrit speech-recognition models.

Detect pronunciation and word-level errors and support phoneme-level comparison.

Provide structured and personalized corrective feedback using an LLM-based tutor.

Analyze Sanskrit prosodic structure such as Laghu/Guru-based rhythm and Anushtup pattern validation.

Track individual learner progress and adapt practice to identified weak areas.

Support deployment as a web application through a Streamlit interface.

Build a practical prototype for automated Sanskrit practice and learner feedback.

5. Major Features and Development Scope

Feature

Description

Status in Current Project

Mispronunciation Detection and Comparison

Identifies incorrect words and provides similarity and assessment information for learner recitations.

Implemented in the assessment engine and feedback layer.

Speech Recognition and Dataset Integration

Uses Sanskrit speech/audio data and associated Sanskrit textual data as reference material and for speech-recognition/model evaluation.

Partially implemented. The app supports local Wav2Vec2 and Groq Whisper transcription, but the full dataset is expected to be placed under the runtime data directory and is not fully included in this repository snapshot.

Phoneme-Weighted Alignment

Supports phoneme-level comparison between the expected Sanskrit pronunciation and learner output.

Implemented through phoneme alignment utilities and weighted scoring logic.

Word-Level Phonetic Playback

Provides focused pronunciation practice and playback at the word level.

Not implemented in the current version.

Alphabet-Level Learning Mode

Supports learning and practicing Sanskrit pronunciation at the alphabet level.

Not implemented in the current version.

Progress Tracking and Analysis

Maintains learner history and analyzes recurring weak areas to support personalized practice.

Implemented using JSON-based per-user history and adaptive learning logic.

LLM Feedback

Generates structured, understandable, personalized, and motivational feedback based on the assessment results.

Implemented through Gemini integration with retrieval-based local context.

Laghu/Guru Detection

Contains Laghu/Guru and syllable analysis for Sanskrit verse; direct audio-based Laghu/Guru classification is not established in the current implementation.

Partially implemented. Text-based meter analysis is present, but direct audio-based classification is not established.

Gana Identification

A complete Gana identification classifier is not present in the current implementation; Gana identification is proposed for Phase II.

Not implemented.

Meter / Chandassu Analysis

Implements Anushtup chandas analysis; extension to additional Sanskrit meters is proposed for Phase II.

Partially implemented for Anushtup-based validation.

Gamification and Personalization

User history, progress tracking, weak-area analysis, and adaptive shloka selection are implemented.

Implemented in the adaptive selector and learner profile modules.

Improved Speech Recognition

Whisper Large V3 / Whisper Large V3 Turbo is available as an external speech-recognition option; no Whisper Large V3 fine-tuning is present in the current implementation.

Partially implemented using Groq-hosted Whisper models; no custom fine-tuning is present.

Application Deployment

A Streamlit web application is present; production/cloud or mobile deployment is not established in the current implementation.

Implemented as a local web app. No production or mobile deployment is included.

User Evaluation

No formal evaluation with at least 50 users is present; user evaluation is proposed for Phase II.

Not conducted in the current repository.

6. Dataset / Data Source

The project is designed around Sanskrit speech/audio data and associated textual reference data. The application expects a corpus organized with Devanagari and SLP1 transcripts and audio recordings indexed by speaker. In the current workspace, the runtime dataset directory is expected to be placed under a local data folder, with transcript files stored in Devanagari and SLP1 formats and reference audio grouped by speaker ID.

The repository includes the application code, model artifacts, and a training/evaluation pipeline, but the complete reference corpus is not included in the current workspace snapshot. Therefore, the project is structured to work with a voice corpus when the required files are available locally.

7. Technology and System Components

Component

Purpose

User Interface

Streamlit-based interface for selecting shlokas, recording audio, viewing assessments, and interacting with the tutor.

Speech Recognition

Configurable speech-recognition backend using local Wav2Vec2 or a hosted Whisper-based service.

Assessment Engine

Compares recognized learner output with the reference text of the selected shloka and produces assessment measures.

Phonemizer and Alignment

Converts Sanskrit reference text into phoneme representations and supports phoneme-level alignment and comparison.

Tutor / LLM Module

Provides contextual explanations, pronunciation guidance, learning advice, and motivational feedback using Gemini or fallback local retrieval.

User History

Stores practice results and supports learner profiling and adaptive practice selection.

Prosody Analysis

Contains Laghu/Guru and syllable/prosodic analysis, with Anushtup chandas validation implemented through the project’s Sanskrit meter utilities.

8. Publication Status

Publication

Status

Sanskrit Tutoring Voice Bot with Accurate Pronunciation Feedback

Not present in the repository as a verified publication record.

Multilingual Affective Personalized Voice Feedback Using LLM for Sanskrit Tutor Voice Bot

Not present in the repository as a verified publication record.

This section should either be removed or clearly marked as future work unless actual publication data is verified.

9. Preliminary Literature Survey

The following studies were selected based on their relevance to Sanskrit speech recognition, Sanskrit speech corpora, transfer learning for Sanskrit ASR, Vedic Sanskrit poetry recognition, and automated Sanskrit prosody analysis.

No.

Paper Title

Year

Key Contribution

1

Automatic Speech Recognition in Sanskrit: A New Speech Corpus and Modelling Insights

2021

Introduced Vāksañcayaḥ, a large Sanskrit speech corpus and investigated acoustic and language-model unit selection for Sanskrit ASR.

2

CTC-Based End-to-End ASR for the Low Resource Sanskrit Language with Spectrogram Augmentation

2021

Developed an end-to-end CTC-based Sanskrit ASR system using mel-spectrogram features and spectrogram augmentation.

3

Automatic Speech Recognition for Sanskrit with Transfer Learning

2025

Applied transfer learning with Whisper for Sanskrit ASR.

4

Vedavani: A Benchmark Corpus for ASR on Vedic Sanskrit Poetry

2025

Introduced a Vedic Sanskrit poetry ASR corpus and benchmarked multilingual speech models.

5

Machine Learning Based System for Identification of Laghu and Guru in Sanskrit Verse

2026

Proposed a machine-learning approach for classifying Sanskrit syllables as Laghu or Guru.

9.1 Comparison of Related Work

No.

Paper / Ref.

Year

Methodology

Dataset Used

Limitations / Research Gap

1

Adiga et al. – Automatic Speech Recognition in Sanskrit

2021

Sanskrit ASR using acoustic and language-model unit selection.

Vāksañcayaḥ.

Focuses on ASR accuracy and corpora rather than learner-oriented pronunciation correction and practice feedback.

2

Savithri & Ramakrishnan – CTC-Based End-to-End ASR for Low Resource Sanskrit

2021

End-to-end CTC ASR using spectrogram augmentation.

Approximately 5.5 hours of Sanskrit speech.

Primarily addresses recognition quality; does not provide an integrated learner feedback system.

3

Sadhukhan & Punyeshwarananda – Automatic Speech Recognition for Sanskrit with Transfer Learning

2025

Transfer learning using Whisper.

Vāksañcayaḥ.

Focuses on transcription rather than detailed phoneme-level learner assessment and adaptive practice.

4

Kumar et al. – Vedavani: A Benchmark Corpus for ASR on Vedic Sanskrit Poetry

2025

Creation of a Vedic Sanskrit poetry corpus and benchmarking of multilingual speech models.

Vedavani.

Concentrates on corpus creation and benchmarking rather than interactive learner feedback.

5

Shastry & Wali – Machine Learning Based System for Identification of Laghu and Guru

2026

Two-stage ML approach for classifying Sanskrit syllables as Laghu or Guru.

Purpose-built syllable dataset.

Addresses prosodic classification but does not by itself provide a complete learner-facing tutoring system.

9.2 Research Gap

Existing research demonstrates substantial progress in Sanskrit speech recognition, speech corpus development, transfer learning, Vedic poetry recognition, and automated prosody analysis. However, these studies generally address individual technical components rather than providing a unified learner-oriented recitation environment. The proposed system combines Sanskrit speech recognition with reference-based pronunciation assessment, phoneme-level comparison, prosody analysis, LLM-generated personalized feedback, learner progress tracking, and adaptive practice. This integrated approach helps bridge the gap between Sanskrit speech-processing research and a practical self-paced learning system for Sanskrit recitation.

10. References

Adiga, D., Kumar, R., Krishna, A., Jyothi, P., Ramakrishnan, G., & Goyal, P. (2021). Automatic Speech Recognition in Sanskrit: A New Speech Corpus and Modelling Insights. Findings of ACL-IJCNLP 2021, 5039–5050.

Savithri, A. C., & Ramakrishnan, A. G. (2021). CTC-Based End-to-End ASR for the Low Resource Sanskrit Language with Spectrogram Augmentation. Proceedings of NCC 2021.

Sadhukhan, B., & Punyeshwarananda, S. (2025). Automatic Speech Recognition for Sanskrit with Transfer Learning. arXiv:2501.10024.

Kumar, S., Ray, P., Beerukuri, A., Kamoji, S., Jagadeeshan, M. B., & Goyal, P. (2025). Vedavani: A Benchmark Corpus for ASR on Vedic Sanskrit Poetry. Computational Sanskrit and Digital Humanities – World Sanskrit Conference 2025.

Shastry, H., & Wali, P. (2026). Machine Learning Based System for Identification of Laghu and Guru in Sanskrit Verse. 2026 International Conference on Artificial Intelligence and Data Engineering (AIDE 2026).

Vāksañcayaḥ – Sanskrit Speech Corpus, IIT Bombay. The corpus contains more than 78 hours of Sanskrit speech and 45,953 recorded sentences.

---

Important note for submission:

The original draft included several items that are not yet present in the project repository as verified implementation details. The main items to correct are:

- Remove or mark publication claims as unverified.
- Clarify that dataset handling is configured for runtime access but the complete corpus is not included in the current workspace snapshot.
- Distinguish between implemented features and future work.
- State clearly that the project is a working prototype and not a production deployment.
- Keep the general report structure, but make the feature-status statements honest and project-specific.
