"""
Speaker Diarization Utilities
Functions for identifying and tracking different speakers in conversations
"""

import re
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter
import logging

logger = logging.getLogger(__name__)

class SpeakerDiarizer:
    """
    Speaker diarization for conversation analysis.
    Identifies and tracks different speakers in conversations.
    """
    
    def __init__(self):
        """Initialize the speaker diarizer."""
        # Common speaker patterns
        self.speaker_patterns = [
            r'^(\w+):\s*(.+)',  # "Speaker: message"
            r'^\[([^\]]+)\]\s*(.+)',  # "[Speaker] message"
            r'^<(\w+)>\s*(.+)',  # "<Speaker> message"
            r'^(\w+)\s*-\s*(.+)',  # "Speaker - message"
            r'^(\w+)\s*:\s*(.+)',  # "Speaker : message" (with spaces)
        ]
        
        # Common speaker names/identifiers
        self.common_speakers = {
            'user', 'agent', 'customer', 'support', 'client', 'patient', 'doctor',
            'therapist', 'counselor', 'teacher', 'student', 'admin', 'moderator',
            'host', 'guest', 'participant', 'speaker', 'person', 'individual'
        }
        
        # Speaker name variations
        self.speaker_variations = {
            'user': ['user', 'u', 'client', 'customer', 'patient'],
            'agent': ['agent', 'a', 'support', 'assistant', 'helper'],
            'system': ['system', 'sys', 'bot', 'ai', 'assistant'],
            'admin': ['admin', 'administrator', 'moderator', 'host'],
        }
    
    def extract_speakers_from_text(self, conversation_text: str) -> List[Dict]:
        """
        Extract speaker information from conversation text.
        
        Args:
            conversation_text: Full conversation text
            
        Returns:
            List of turns with speaker information
        """
        lines = conversation_text.strip().split('\n')
        turns = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            speaker, message = self._extract_speaker_and_message(line)
            
            if message:  # Only include turns with actual messages
                turn = {
                    'index': i,
                    'original_line': line,
                    'speaker': speaker,
                    'message': message,
                    'speaker_confidence': self._calculate_speaker_confidence(speaker, message)
                }
                turns.append(turn)
        
        return turns
    
    def _extract_speaker_and_message(self, line: str) -> Tuple[Optional[str], str]:
        """
        Extract speaker and message from a line.
        
        Args:
            line: Input line
            
        Returns:
            Tuple of (speaker, message)
        """
        for pattern in self.speaker_patterns:
            match = re.match(pattern, line)
            if match:
                speaker = match.group(1).strip()
                message = match.group(2).strip()
                return speaker, message
        
        return None, line
    
    def _calculate_speaker_confidence(self, speaker: Optional[str], message: str) -> float:
        """
        Calculate confidence in speaker identification.
        
        Args:
            speaker: Identified speaker
            message: Message content
            
        Returns:
            Confidence score (0-1)
        """
        if not speaker:
            return 0.0
        
        confidence = 0.5  # Base confidence
        
        # Check if speaker is in common speakers
        if speaker.lower() in self.common_speakers:
            confidence += 0.3
        
        # Check if speaker follows common patterns
        if re.match(r'^[A-Za-z]+$', speaker):  # Only letters
            confidence += 0.1
        
        # Check message length (longer messages might be more reliable)
        if len(message) > 10:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def identify_speaker_types(self, turns: List[Dict]) -> Dict[str, List[str]]:
        """
        Identify different types of speakers in the conversation.
        
        Args:
            turns: List of conversation turns
            
        Returns:
            Dictionary mapping speaker types to speaker names
        """
        speaker_counts = Counter()
        speaker_messages = defaultdict(list)
        
        # Count speaker occurrences and collect messages
        for turn in turns:
            speaker = turn.get('speaker')
            if speaker:
                speaker_counts[speaker.lower()] += 1
                speaker_messages[speaker.lower()].append(turn['message'])
        
        # Categorize speakers
        speaker_types = {
            'primary_speakers': [],
            'secondary_speakers': [],
            'system_speakers': [],
            'unknown_speakers': []
        }
        
        total_turns = len(turns)
        
        for speaker, count in speaker_counts.most_common():
            percentage = count / total_turns
            
            # Determine speaker type based on frequency and name
            if percentage > 0.3:  # More than 30% of turns
                speaker_types['primary_speakers'].append(speaker)
            elif percentage > 0.1:  # More than 10% of turns
                speaker_types['secondary_speakers'].append(speaker)
            elif self._is_system_speaker(speaker):
                speaker_types['system_speakers'].append(speaker)
            else:
                speaker_types['unknown_speakers'].append(speaker)
        
        return speaker_types
    
    def _is_system_speaker(self, speaker: str) -> bool:
        """
        Check if a speaker is likely a system/bot speaker.
        
        Args:
            speaker: Speaker name
            
        Returns:
            True if likely a system speaker
        """
        system_indicators = {
            'bot', 'ai', 'assistant', 'system', 'sys', 'auto', 'robot',
            'chatbot', 'virtual', 'digital', 'smart'
        }
        
        speaker_lower = speaker.lower()
        return any(indicator in speaker_lower for indicator in system_indicators)
    
    def normalize_speaker_names(self, turns: List[Dict]) -> List[Dict]:
        """
        Normalize speaker names to standard formats.
        
        Args:
            turns: List of conversation turns
            
        Returns:
            List of turns with normalized speaker names
        """
        normalized_turns = []
        speaker_mapping = {}
        
        for turn in turns:
            original_speaker = turn.get('speaker')
            if not original_speaker:
                normalized_turns.append(turn)
                continue
            
            # Check if we've seen this speaker before
            if original_speaker.lower() not in speaker_mapping:
                normalized_name = self._normalize_speaker_name(original_speaker)
                speaker_mapping[original_speaker.lower()] = normalized_name
            
            # Create new turn with normalized speaker
            normalized_turn = turn.copy()
            normalized_turn['speaker'] = speaker_mapping[original_speaker.lower()]
            normalized_turn['original_speaker'] = original_speaker
            normalized_turns.append(normalized_turn)
        
        return normalized_turns
    
    def _normalize_speaker_name(self, speaker: str) -> str:
        """
        Normalize a speaker name to a standard format.
        
        Args:
            speaker: Original speaker name
            
        Returns:
            Normalized speaker name
        """
        speaker_lower = speaker.lower()
        
        # Check for variations
        for standard_name, variations in self.speaker_variations.items():
            if speaker_lower in variations:
                return standard_name.title()
        
        # Check for common patterns
        if speaker_lower in self.common_speakers:
            return speaker.title()
        
        # If it's a short name (1-2 characters), might be an abbreviation
        if len(speaker) <= 2:
            return speaker.upper()
        
        # Otherwise, return as is but capitalized
        return speaker.title()
    
    def analyze_speaker_patterns(self, turns: List[Dict]) -> Dict:
        """
        Analyze patterns in speaker interactions.
        
        Args:
            turns: List of conversation turns
            
        Returns:
            Dictionary with speaker pattern analysis
        """
        if not turns:
            return {}
        
        # Extract speaker sequence
        speakers = [turn.get('speaker', 'Unknown') for turn in turns]
        
        # Calculate speaker statistics
        speaker_counts = Counter(speakers)
        total_turns = len(speakers)
        
        # Find speaker transitions
        transitions = []
        for i in range(1, len(speakers)):
            from_speaker = speakers[i-1]
            to_speaker = speakers[i]
            if from_speaker != to_speaker:
                transitions.append((from_speaker, to_speaker))
        
        # Calculate transition probabilities
        transition_counts = Counter(transitions)
        transition_probs = {}
        
        for (from_speaker, to_speaker), count in transition_counts.items():
            if from_speaker not in transition_probs:
                transition_probs[from_speaker] = {}
            transition_probs[from_speaker][to_speaker] = count / speaker_counts[from_speaker]
        
        # Find conversation patterns
        patterns = self._identify_conversation_patterns(speakers)
        
        return {
            'total_turns': total_turns,
            'unique_speakers': len(speaker_counts),
            'speaker_distribution': dict(speaker_counts),
            'speaker_percentages': {s: c/total_turns for s, c in speaker_counts.items()},
            'transitions': transitions,
            'transition_probabilities': transition_probs,
            'conversation_patterns': patterns,
            'dominant_speaker': speaker_counts.most_common(1)[0][0] if speaker_counts else None
        }
    
    def _identify_conversation_patterns(self, speakers: List[str]) -> Dict:
        """
        Identify common conversation patterns.
        
        Args:
            speakers: List of speakers in order
            
        Returns:
            Dictionary with identified patterns
        """
        patterns = {
            'turn_taking': False,
            'monologue': False,
            'dialogue': False,
            'group_conversation': False,
            'back_and_forth': False
        }
        
        unique_speakers = set(speakers)
        speaker_counts = Counter(speakers)
        
        # Check for different patterns
        if len(unique_speakers) == 1:
            patterns['monologue'] = True
        elif len(unique_speakers) == 2:
            patterns['dialogue'] = True
            
            # Check for back-and-forth pattern
            if len(speakers) >= 4:
                alternating = True
                for i in range(2, len(speakers)):
                    if speakers[i] == speakers[i-2]:
                        alternating = False
                        break
                patterns['back_and_forth'] = alternating
        else:
            patterns['group_conversation'] = True
        
        # Check for turn-taking (speakers don't repeat immediately)
        turn_taking = True
        for i in range(1, len(speakers)):
            if speakers[i] == speakers[i-1]:
                turn_taking = False
                break
        patterns['turn_taking'] = turn_taking
        
        return patterns
    
    def get_speaker_statistics(self, turns: List[Dict]) -> Dict:
        """
        Get comprehensive statistics about speakers in the conversation.
        
        Args:
            turns: List of conversation turns
            
        Returns:
            Dictionary with speaker statistics
        """
        if not turns:
            return {}
        
        # Extract speaker information
        speakers = [turn.get('speaker', 'Unknown') for turn in turns]
        messages = [turn.get('message', '') for turn in turns]
        
        # Basic statistics
        speaker_counts = Counter(speakers)
        total_turns = len(turns)
        
        # Message length statistics per speaker
        speaker_message_lengths = defaultdict(list)
        for speaker, message in zip(speakers, messages):
            speaker_message_lengths[speaker].append(len(message))
        
        speaker_stats = {}
        for speaker, lengths in speaker_message_lengths.items():
            speaker_stats[speaker] = {
                'turn_count': speaker_counts[speaker],
                'percentage': speaker_counts[speaker] / total_turns,
                'avg_message_length': sum(lengths) / len(lengths),
                'min_message_length': min(lengths),
                'max_message_length': max(lengths),
                'total_characters': sum(lengths)
            }
        
        # Overall statistics
        all_lengths = [len(msg) for msg in messages]
        
        return {
            'total_turns': total_turns,
            'unique_speakers': len(speaker_counts),
            'speaker_statistics': speaker_stats,
            'overall_stats': {
                'avg_message_length': sum(all_lengths) / len(all_lengths),
                'min_message_length': min(all_lengths),
                'max_message_length': max(all_lengths),
                'total_characters': sum(all_lengths)
            },
            'speaker_ranking': speaker_counts.most_common()
        } 