"""
Anushtup Chandas Meter Analysis Module
======================================
Implements the rules for Anushtup meter (अनुष्टुप् छन्दस्) in Sanskrit poetry.

Rules:
- 4 padas (quarters) per shloka
- 8 syllables per pada (32 total)
- Odd padas (1, 3): 5th syllable = Laghu (L), 6th syllable = Guru (G)
- Even padas (2, 4): 7th syllable = Laghu (L)
"""
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
import os
from pathlib import Path

try:
    from analysis.lg_lstm_inference import get_lg_text_predictor
except ModuleNotFoundError:  # pragma: no cover - package import fallback
    try:
        from .lg_lstm_inference import get_lg_text_predictor
    except ImportError:  # pragma: no cover - direct script fallback
        from lg_lstm_inference import get_lg_text_predictor

# Sanskrit character classifications
DEVANAGARI_VOWELS = set('अआइईउऊऋॠऌॡएऐओऔ')
DEVANAGARI_MATRAS = set('ािीुूृॄेैोौंःँ॒॑')
DEVANAGARI_VIRAMA = '्'
DEVANAGARI_CONSONANTS = set('कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळक्षज्ञ')

# Characters that complete a syllable when encountered
SYLLABLE_END_MARKERS = set('ंःँ')


@dataclass
class Syllable:
    """Represents a single syllable with its properties"""
    text: str           # Original Devanagari text
    is_guru: bool       # True if Guru (long), False if Laghu (short)
    position: int       # Position in the pada (1-8)
    pada_num: int       # Which pada (1-4)
    
    @property
    def meter_symbol(self) -> str:
        return '–' if self.is_guru else '◡'
    
    @property
    def lg_char(self) -> str:
        return 'G' if self.is_guru else 'L'


@dataclass
class Pada:
    """Represents a quarter (pada) of a shloka"""
    number: int         # 1-4
    syllables: List[Syllable]
    is_odd: bool        # True for pada 1, 3; False for pada 2, 4
    
    @property
    def syllable_count(self) -> int:
        return len(self.syllables)
    
    @property
    def lg_pattern(self) -> str:
        return ''.join(s.lg_char for s in self.syllables)
    
    def validate_anushtup_rules(self) -> Dict:
        """
        Validate Anushtup rules for this pada.
        Returns a dict with validation results.
        """
        results = {
            'valid': True,
            'syllable_count_ok': self.syllable_count == 8,
            'errors': [],
            'rule_checks': []
        }
        
        if self.syllable_count != 8:
            results['valid'] = False
            results['errors'].append(f"Pada {self.number} has {self.syllable_count} syllables (need 8)")
        
        if self.syllable_count >= 6:
            if self.is_odd:
                # Odd pada: 5th = Laghu, 6th = Guru
                fifth = self.syllables[4] if len(self.syllables) > 4 else None
                sixth = self.syllables[5] if len(self.syllables) > 5 else None
                
                if fifth:
                    rule_5 = {
                        'position': 5,
                        'expected': 'L',
                        'actual': fifth.lg_char,
                        'correct': not fifth.is_guru,
                        'syllable': fifth.text
                    }
                    results['rule_checks'].append(rule_5)
                    if fifth.is_guru:
                        results['valid'] = False
                        results['errors'].append(f"Position 5 should be Laghu (◡), found Guru (–): '{fifth.text}'")
                
                if sixth:
                    rule_6 = {
                        'position': 6,
                        'expected': 'G',
                        'actual': sixth.lg_char,
                        'correct': sixth.is_guru,
                        'syllable': sixth.text
                    }
                    results['rule_checks'].append(rule_6)
                    if not sixth.is_guru:
                        results['valid'] = False
                        results['errors'].append(f"Position 6 should be Guru (–), found Laghu (◡): '{sixth.text}'")
            else:
                # Even pada: 7th = Laghu
                seventh = self.syllables[6] if len(self.syllables) > 6 else None
                
                if seventh:
                    rule_7 = {
                        'position': 7,
                        'expected': 'L',
                        'actual': seventh.lg_char,
                        'correct': not seventh.is_guru,
                        'syllable': seventh.text
                    }
                    results['rule_checks'].append(rule_7)
                    if seventh.is_guru:
                        results['valid'] = False
                        results['errors'].append(f"Position 7 should be Laghu (◡), found Guru (–): '{seventh.text}'")
        
        return results


@dataclass
class AnushtupShloka:
    """Represents a complete Anushtup shloka with 4 padas"""
    original_text: str
    padas: List[Pada]
    
    @property
    def total_syllables(self) -> int:
        return sum(pada.syllable_count for pada in self.padas)
    
    @property
    def is_valid_anushtup(self) -> bool:
        """Check if this is a valid Anushtup meter"""
        if self.total_syllables != 32:
            return False
        return all(pada.validate_anushtup_rules()['valid'] for pada in self.padas)
    
    def get_validation_report(self) -> Dict:
        """Get detailed validation report"""
        report = {
            'total_syllables': self.total_syllables,
            'expected_syllables': 32,
            'syllable_count_ok': self.total_syllables == 32,
            'is_perfect_anushtup': True,
            'padas': []
        }
        
        for pada in self.padas:
            pada_validation = pada.validate_anushtup_rules()
            pada_info = {
                'number': pada.number,
                'syllable_count': pada.syllable_count,
                'lg_pattern': pada.lg_pattern,
                'is_odd': pada.is_odd,
                'validation': pada_validation
            }
            report['padas'].append(pada_info)
            if not pada_validation['valid']:
                report['is_perfect_anushtup'] = False
        
        return report


class AnushtupAnalyzer:
    """
    Analyzer for Anushtup Chandas meter.
    Handles syllable extraction and rule validation.
    """
    
    def __init__(self):
        # Reference pitch patterns storage
        self.reference_data_path = Path(__file__).resolve().parent / "data" / "anushtup_reference"
        self.reference_data_path.mkdir(parents=True, exist_ok=True)
        self._lg_predictor = get_lg_text_predictor()

    def _split_into_syllable_text(self, text: str) -> List[str]:
        """
        Split Devanagari text into syllable text units.
        """
        text = self._clean_text(text)
        words = [word for word in re.split(r'[\s।॥|]+', text) if word]
        syllables: List[str] = []

        for word in words:
            syllables.extend(self._split_word_into_syllables(word))

        return syllables

    def _split_word_into_syllables(self, word: str) -> List[str]:
        """Split one Devanagari word into approximate spoken syllables."""
        syllables: List[str] = []
        i = 0

        while i < len(word):
            start = i
            found_nucleus = False

            while i < len(word):
                char = word[i]

                if char in DEVANAGARI_VOWELS:
                    i += 1
                    found_nucleus = True
                    break

                if char in DEVANAGARI_CONSONANTS or self._is_consonant(char):
                    next_char = word[i + 1] if i + 1 < len(word) else ""

                    if next_char == DEVANAGARI_VIRAMA:
                        i += 2
                        continue

                    if next_char in DEVANAGARI_MATRAS:
                        i += 2
                        found_nucleus = True
                        break

                    i += 1
                    found_nucleus = True
                    break

                i += 1

            while i < len(word) and word[i] in SYLLABLE_END_MARKERS:
                i += 1

            if not found_nucleus:
                remainder = word[start:i]
                if remainder:
                    if syllables:
                        syllables[-1] += remainder
                    else:
                        syllables.append(remainder)
                continue

            if not self._has_future_nucleus(word, i):
                i = len(word)

            syllables.append(word[start:i])

        return [s for s in syllables if s]

    def _has_future_nucleus(self, word: str, start: int) -> bool:
        """Return True if the remaining substring can form another vowel-bearing syllable."""
        i = start
        while i < len(word):
            char = word[i]

            if char in DEVANAGARI_VOWELS:
                return True

            if char in DEVANAGARI_CONSONANTS or self._is_consonant(char):
                next_char = word[i + 1] if i + 1 < len(word) else ""
                if next_char == DEVANAGARI_VIRAMA:
                    i += 2
                    continue
                return True

            i += 1

        return False

    def get_syllable_analysis(self, text: str, use_model: bool = True) -> Dict:
        """Return syllable splits plus model metadata for the UI."""
        syllable_texts = self._split_into_syllable_text(text)
        analysis = {
            'source': 'lstm',
            'model_available': self._lg_predictor.available,
            'model_error': self._lg_predictor.error,
            'anushtup_pred': None,
            'anushtup_confidence': None,
            'used_model': False,
            'truncated': False,
            'syllables': []
        }

        if not syllable_texts:
            return analysis

        if not use_model:
            raise RuntimeError("Rule-based Laghu/Guru classification has been removed; use the LSTM model.")

        prediction = self._lg_predictor.predict_for_syllables(syllable_texts)
        predictor_rows = prediction.get('rows', [])
        if not prediction.get('available') or len(predictor_rows) != len(syllable_texts):
            details = prediction.get('error') or self._lg_predictor.error
            if not details:
                input_count = prediction.get('input_syllable_count', len(syllable_texts))
                processed_count = prediction.get('processed_syllable_count', len(predictor_rows))
                max_syllables = prediction.get('max_syllables')
                if prediction.get('truncated'):
                    details = (
                        f"input has {input_count} syllables but the model supports only "
                        f"{max_syllables}; {processed_count} syllables were processed"
                    )
                else:
                    details = (
                        f"prediction count mismatch: got {len(predictor_rows)} labels for "
                        f"{len(syllable_texts)} syllables"
                    )
            raise RuntimeError(
                f"LSTM Laghu/Guru prediction unavailable: {details}"
            )

        analysis['used_model'] = True
        analysis['anushtup_pred'] = prediction.get('anushtup_pred')
        analysis['anushtup_confidence'] = prediction.get('anushtup_confidence')
        analysis['truncated'] = prediction.get('truncated', False)

        for idx, syllable_text in enumerate(syllable_texts):
            predicted_row = predictor_rows[idx]
            analysis['syllables'].append({
                'text': syllable_text,
                'is_guru': predicted_row['is_guru'],
                'position': idx + 1,
                'prediction_confidence': predicted_row['confidence'],
                'prediction_label': predicted_row['label'],
                'hk_syllable': predicted_row['hk_syllable'],
            })

        return analysis

    def split_into_syllables(self, text: str, use_model: bool = True) -> List[Tuple[str, bool]]:
        """
        Split Devanagari text into syllables and determine Laghu/Guru.

        Uses the shared LSTM model for Laghu/Guru classification.
        """
        analysis = self.get_syllable_analysis(text, use_model=use_model)
        return [(row['text'], row['is_guru']) for row in analysis['syllables']]
    
    def _clean_text(self, text: str) -> str:
        """Remove extra whitespace and normalize"""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text.strip())
        return text
    
    def _is_consonant(self, char: str) -> bool:
        """Check if character is a Devanagari consonant"""
        code = ord(char)
        return 0x0915 <= code <= 0x0939  # क to ह
    
    def analyze_shloka(self, text: str) -> AnushtupShloka:
        """
        Analyze a shloka and extract padas.
        """
        syllable_analysis = self.get_syllable_analysis(text)
        syllables_data = [
            (row['text'], row['is_guru'])
            for row in syllable_analysis['syllables']
        ]
        
        # Create syllable objects
        all_syllables = []
        for idx, (syllable_text, is_guru) in enumerate(syllables_data):
            pada_num = (idx // 8) + 1
            position = (idx % 8) + 1
            
            syllable = Syllable(
                text=syllable_text,
                is_guru=is_guru,
                position=position,
                pada_num=pada_num
            )
            all_syllables.append(syllable)
        
        # Group into padas
        padas = []
        for pada_idx in range(4):
            start = pada_idx * 8
            end = start + 8
            pada_syllables = all_syllables[start:end] if start < len(all_syllables) else []
            
            # Handle incomplete padas
            if start < len(all_syllables):
                pada_syllables = all_syllables[start:min(end, len(all_syllables))]
            else:
                pada_syllables = []
            
            pada = Pada(
                number=pada_idx + 1,
                syllables=pada_syllables,
                is_odd=(pada_idx % 2 == 0)  # 0, 2 are odd padas (1, 3)
            )
            padas.append(pada)
        
        return AnushtupShloka(
            original_text=text,
            padas=padas
        )
    
    def save_reference_pitch(self, pada_type: str, pitch_data: List[Dict], audio_bytes: bytes = None):
        """
        Save reference pitch pattern for odd or even pada.
        
        Args:
            pada_type: 'odd' or 'even'
            pitch_data: List of pitch data per syllable
            audio_bytes: Optional reference audio
        """
        ref_file = self.reference_data_path / f"{pada_type}_pada_reference.json"
        
        data = {
            'pada_type': pada_type,
            'syllable_count': 8,
            'pitch_pattern': pitch_data
        }
        
        with open(ref_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        # Save audio if provided
        if audio_bytes:
            audio_file = self.reference_data_path / f"{pada_type}_pada_reference.wav"
            with open(audio_file, 'wb') as f:
                f.write(audio_bytes)
    
    def load_reference_pitch(self, pada_type: str) -> Optional[Dict]:
        """Load reference pitch pattern for odd or even pada"""
        ref_file = self.reference_data_path / f"{pada_type}_pada_reference.json"
        
        if ref_file.exists():
            with open(ref_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def load_reference_audio(self, pada_type: str) -> Optional[bytes]:
        """Load reference audio for odd or even pada"""
        audio_file = self.reference_data_path / f"{pada_type}_pada_reference.wav"
        
        if audio_file.exists():
            with open(audio_file, 'rb') as f:
                return f.read()
        return None
    
    def delete_reference_pitch(self, pada_type: str) -> bool:
        """
        Delete reference pitch pattern and audio for odd or even pada.
        
        Args:
            pada_type: 'odd' or 'even'
            
        Returns:
            True if files were deleted, False if no files existed
        """
        deleted = False
        
        # Delete JSON file
        ref_file = self.reference_data_path / f"{pada_type}_pada_reference.json"
        if ref_file.exists():
            ref_file.unlink()
            deleted = True
        
        # Delete audio file
        audio_file = self.reference_data_path / f"{pada_type}_pada_reference.wav"
        if audio_file.exists():
            audio_file.unlink()
            deleted = True
        
        return deleted
    
    def has_saved_references(self) -> Dict[str, bool]:
        """Check which reference patterns are saved"""
        odd_ref = self.reference_data_path / "odd_pada_reference.json"
        even_ref = self.reference_data_path / "even_pada_reference.json"
        
        return {
            'odd': odd_ref.exists(),
            'even': even_ref.exists(),
            'both': odd_ref.exists() and even_ref.exists()
        }
    
    def get_chanting_guide(self, shloka: AnushtupShloka) -> Dict:
        """
        Generate chanting guide for a shloka using stored reference pitches.
        """
        odd_ref = self.load_reference_pitch('odd')
        even_ref = self.load_reference_pitch('even')
        
        guide = {
            'shloka': shloka.original_text,
            'padas': []
        }
        
        for pada in shloka.padas:
            ref_pitch = odd_ref if pada.is_odd else even_ref
            
            pada_guide = {
                'number': pada.number,
                'type': 'odd' if pada.is_odd else 'even',
                'syllables': [],
                'reference_available': ref_pitch is not None
            }
            
            for i, syllable in enumerate(pada.syllables):
                syl_guide = {
                    'text': syllable.text,
                    'meter': syllable.meter_symbol,
                    'is_guru': syllable.is_guru,
                    'position': syllable.position
                }
                
                # Add pitch guidance if reference available
                if ref_pitch and i < len(ref_pitch.get('pitch_pattern', [])):
                    syl_guide['reference_pitch'] = ref_pitch['pitch_pattern'][i]
                
                pada_guide['syllables'].append(syl_guide)
            
            guide['padas'].append(pada_guide)
        
        return guide


def fix_whisper_transcription(text: str) -> str:
    """
    Fix common Whisper transcription errors for Sanskrit.
    
    Whisper often incorrectly splits conjuncts:
    - श्रि → श् + रि (incorrect)
    - श्री → श् + री (incorrect)
    
    This function attempts to fix such issues.
    """
    # Common misrecognized patterns and their corrections
    # Format: (wrong_pattern, correct_pattern)
    corrections = [
        # श्र combinations
        (r'श्\s*र', 'श्र'),
        (r'श्\s+रि', 'श्रि'),
        (r'श्\s+री', 'श्री'),
        (r'श्\s+रु', 'श्रु'),
        (r'श्\s+रू', 'श्रू'),
        
        # क्ष combinations  
        (r'क्\s*ष', 'क्ष'),
        
        # ज्ञ combinations
        (r'ज्\s*ञ', 'ज्ञ'),
        
        # त्र combinations
        (r'त्\s*र', 'त्र'),
        
        # प्र combinations
        (r'प्\s*र', 'प्र'),
        
        # द्र combinations
        (r'द्\s*र', 'द्र'),
        
        # ब्र combinations
        (r'ब्\s*र', 'ब्र'),
        
        # म्र combinations
        (r'म्\s*र', 'म्र'),
        
        # न्य combinations
        (r'न्\s*य', 'न्य'),
        
        # स्त combinations
        (r'स्\s*त', 'स्त'),
        
        # स्थ combinations
        (r'स्\s*थ', 'स्थ'),
        
        # न्द combinations
        (r'न्\s*द', 'न्द'),
        
        # म्ब combinations
        (r'म्\s*ब', 'म्ब'),
        
        # Common word-specific fixes
        (r'श्री\s*मा\s*ता', 'श्रीमाता'),
        (r'महा\s*राज्\s*ञी', 'महाराज्ञी'),
        (r'महा\s*राणी', 'महाराणी'),
        
        # Fix extra spaces around halant
        (r'(\u0915-\u0939)्\s+', r'\1्'),  # Remove space after halant
        
        # Common transcription errors
        (r'सिं\s*हा\s*स\s*ने', 'सिंहासने'),
        (r'चि\s*द\s*ग्नि', 'चिदग्नि'),
        (r'निकुं\s*ड', 'निकुण्ड'),
    ]
    
    result = text
    for wrong, correct in corrections:
        result = re.sub(wrong, correct, result)
    
    # General cleanup: remove extra spaces
    result = re.sub(r'\s+', ' ', result).strip()
    
    return result


def identify_conjunct_breaks(text: str) -> List[Dict]:
    """
    Identify potential conjunct breaks in text.
    Returns list of potential issues with suggestions.
    """
    issues = []
    
    # Pattern: consonant + halant + space + consonant (should be joined)
    pattern = r'([क-ह])्\s+([क-ह])'
    
    for match in re.finditer(pattern, text):
        issues.append({
            'position': match.start(),
            'found': match.group(0),
            'suggestion': match.group(1) + '्' + match.group(2),
            'type': 'broken_conjunct'
        })
    
    # Pattern: halant at word end (unusual in Sanskrit)
    end_halant = r'([क-ह])्(\s|$)'
    for match in re.finditer(end_halant, text):
        # Check if this might be part of a broken conjunct
        pos = match.end()
        if pos < len(text) and text[pos] in 'कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ':
            issues.append({
                'position': match.start(),
                'found': match.group(0),
                'suggestion': 'May be broken conjunct - check next character',
                'type': 'trailing_halant'
            })
    
    return issues


# Singleton analyzer instance
_analyzer = None

def get_analyzer() -> AnushtupAnalyzer:
    """Get singleton analyzer instance"""
    global _analyzer
    if _analyzer is None:
        _analyzer = AnushtupAnalyzer()
    return _analyzer
