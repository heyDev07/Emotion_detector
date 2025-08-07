"""
Text Processing Utilities
Functions for cleaning and preprocessing conversation text
"""

import re
import nltk
from typing import List, Dict, Tuple, Optional
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

logger = logging.getLogger(__name__)

class TextProcessor:
    """
    Text processing utilities for conversation analysis.
    """
    
    def __init__(self):
        """Initialize the text processor."""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Common conversation patterns
        self.speaker_patterns = [
            r'^(\w+):\s*(.+)',  # "Speaker: message"
            r'^\[([^\]]+)\]\s*(.+)',  # "[Speaker] message"
            r'^<(\w+)>\s*(.+)',  # "<Speaker> message"
            r'^(\w+)\s*-\s*(.+)',  # "Speaker - message"
        ]
        
        # Timestamp patterns
        self.timestamp_patterns = [
            r'\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\]',  # [2024-01-15 10:30:15]
            r'(\d{2}:\d{2}:\d{2})',  # 10:30:15
            r'(\d{1,2}:\d{2}\s*[AP]M)',  # 10:30 AM
        ]
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\!\?\,\;\:\-\(\)]', '', text)
        
        # Normalize punctuation
        text = re.sub(r'\.{2,}', '.', text)  # Multiple dots to single
        text = re.sub(r'\!{2,}', '!', text)  # Multiple exclamation marks
        text = re.sub(r'\?{2,}', '?', text)  # Multiple question marks
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def extract_speaker_and_message(self, line: str) -> Tuple[Optional[str], str]:
        """
        Extract speaker and message from a conversation line.
        
        Args:
            line: Input line
            
        Returns:
            Tuple of (speaker, message)
        """
        line = line.strip()
        
        for pattern in self.speaker_patterns:
            match = re.match(pattern, line)
            if match:
                speaker = match.group(1).strip()
                message = match.group(2).strip()
                return speaker, message
        
        # If no speaker pattern found, return None for speaker
        return None, line
    
    def extract_timestamp(self, line: str) -> Optional[str]:
        """
        Extract timestamp from a line.
        
        Args:
            line: Input line
            
        Returns:
            Timestamp string or None
        """
        for pattern in self.timestamp_patterns:
            match = re.search(pattern, line)
            if match:
                return match.group(1)
        return None
    
    def tokenize_sentences(self, text: str) -> List[str]:
        """
        Tokenize text into sentences.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        return sent_tokenize(text)
    
    def tokenize_words(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of words
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, words: List[str]) -> List[str]:
        """
        Remove stopwords from a list of words.
        
        Args:
            words: List of words
            
        Returns:
            List of words without stopwords
        """
        return [word for word in words if word.lower() not in self.stop_words]
    
    def lemmatize_words(self, words: List[str]) -> List[str]:
        """
        Lemmatize a list of words.
        
        Args:
            words: List of words
            
        Returns:
            List of lemmatized words
        """
        return [self.lemmatizer.lemmatize(word) for word in words]
    
    def preprocess_for_emotion(self, text: str) -> str:
        """
        Preprocess text specifically for emotion analysis.
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Tokenize into sentences
        sentences = self.tokenize_sentences(text)
        
        # Process each sentence
        processed_sentences = []
        for sentence in sentences:
            # Tokenize words
            words = self.tokenize_words(sentence)
            
            # Remove stopwords (but keep emotional words)
            words = self.remove_stopwords(words)
            
            # Lemmatize
            words = self.lemmatize_words(words)
            
            # Rejoin
            processed_sentence = ' '.join(words)
            if processed_sentence.strip():
                processed_sentences.append(processed_sentence)
        
        return ' '.join(processed_sentences)
    
    def split_conversation(self, conversation_text: str) -> List[Dict]:
        """
        Split conversation text into individual turns.
        
        Args:
            conversation_text: Full conversation text
            
        Returns:
            List of conversation turns with metadata
        """
        lines = conversation_text.strip().split('\n')
        turns = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Extract timestamp
            timestamp = self.extract_timestamp(line)
            
            # Extract speaker and message
            speaker, message = self.extract_speaker_and_message(line)
            
            # Clean message
            cleaned_message = self.clean_text(message) if message else ""
            
            if cleaned_message:
                turn = {
                    'index': i,
                    'original_line': line,
                    'speaker': speaker,
                    'message': cleaned_message,
                    'timestamp': timestamp,
                    'processed_message': self.preprocess_for_emotion(cleaned_message)
                }
                turns.append(turn)
        
        return turns
    
    def detect_conversation_format(self, conversation_text: str) -> str:
        """
        Detect the format of the conversation.
        
        Args:
            conversation_text: Conversation text
            
        Returns:
            Format type ('simple', 'timestamped', 'mixed', 'unknown')
        """
        lines = conversation_text.strip().split('\n')
        has_speakers = False
        has_timestamps = False
        
        for line in lines[:10]:  # Check first 10 lines
            if self.extract_speaker_and_message(line)[0]:
                has_speakers = True
            if self.extract_timestamp(line):
                has_timestamps = True
        
        if has_speakers and has_timestamps:
            return 'mixed'
        elif has_speakers:
            return 'simple'
        elif has_timestamps:
            return 'timestamped'
        else:
            return 'unknown'
    
    def normalize_conversation_format(self, conversation_text: str, 
                                    target_format: str = 'simple') -> str:
        """
        Normalize conversation to a specific format.
        
        Args:
            conversation_text: Input conversation text
            target_format: Target format ('simple', 'timestamped')
            
        Returns:
            Normalized conversation text
        """
        turns = self.split_conversation(conversation_text)
        normalized_lines = []
        
        for turn in turns:
            if target_format == 'simple':
                if turn['speaker']:
                    line = f"{turn['speaker']}: {turn['message']}"
                else:
                    line = turn['message']
            elif target_format == 'timestamped':
                timestamp = turn['timestamp'] or "[No timestamp]"
                if turn['speaker']:
                    line = f"[{timestamp}] {turn['speaker']}: {turn['message']}"
                else:
                    line = f"[{timestamp}] {turn['message']}"
            else:
                line = turn['original_line']
            
            normalized_lines.append(line)
        
        return '\n'.join(normalized_lines)
    
    def extract_emotional_keywords(self, text: str) -> List[str]:
        """
        Extract potential emotional keywords from text.
        
        Args:
            text: Input text
            
        Returns:
            List of emotional keywords
        """
        # Common emotional keywords
        emotional_keywords = {
            'positive': ['happy', 'joy', 'excited', 'love', 'great', 'wonderful', 'amazing', 'fantastic', 'excellent'],
            'negative': ['sad', 'angry', 'frustrated', 'disappointed', 'terrible', 'awful', 'horrible', 'upset'],
            'intense': ['very', 'extremely', 'really', 'so', 'much', 'lot', 'huge', 'massive'],
            'moderate': ['somewhat', 'kind of', 'sort of', 'a bit', 'slightly', 'moderately'],
            'uncertainty': ['maybe', 'perhaps', 'possibly', 'might', 'could', 'would', 'should']
        }
        
        words = self.tokenize_words(text.lower())
        found_keywords = []
        
        for word in words:
            for category, keywords in emotional_keywords.items():
                if word in keywords:
                    found_keywords.append((word, category))
        
        return found_keywords
    
    def calculate_text_complexity(self, text: str) -> Dict:
        """
        Calculate text complexity metrics.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with complexity metrics
        """
        sentences = self.tokenize_sentences(text)
        words = self.tokenize_words(text)
        
        # Basic metrics
        num_sentences = len(sentences)
        num_words = len(words)
        num_unique_words = len(set(words))
        
        # Calculate averages
        avg_sentence_length = num_words / max(1, num_sentences)
        avg_word_length = sum(len(word) for word in words) / max(1, num_words)
        
        # Lexical diversity (Type-Token Ratio)
        lexical_diversity = num_unique_words / max(1, num_words)
        
        return {
            'num_sentences': num_sentences,
            'num_words': num_words,
            'num_unique_words': num_unique_words,
            'avg_sentence_length': avg_sentence_length,
            'avg_word_length': avg_word_length,
            'lexical_diversity': lexical_diversity
        } 