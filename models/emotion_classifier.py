"""
Emotion Classifier using Transformer Models
Supports multiple pre-trained models for emotion classification
"""

import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    pipeline
)
from typing import List, Dict, Tuple, Optional
import logging
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmotionClassifier:
    """
    A transformer-based emotion classifier that can detect 28 different emotions
    using pre-trained models from Hugging Face.
    """
    
    def __init__(self, model_name: str = "SamLowe/roberta-base-go_emotions", 
                 device: Optional[str] = None,
                 confidence_threshold: float = 0.15):
        """
        Initialize the emotion classifier.
        
        Args:
            model_name: Name of the pre-trained model to use
            device: Device to run the model on ('cpu', 'cuda', or None for auto)
            confidence_threshold: Minimum confidence to consider an emotion (default: 0.15)
        """
        self.model_name = model_name
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = confidence_threshold
        
        # Emotion labels for the Go Emotions dataset
        self.emotion_labels = [
            'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
            'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
            'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
            'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
            'relief', 'remorse', 'sadness', 'surprise', 'neutral'
        ]
        
        # Emotional keywords to boost detection
        self.emotion_keywords = {
            'joy': ['happy', 'excited', 'great', 'wonderful', 'amazing', 'fantastic', 'awesome', 'delighted', 'thrilled'],
            'sadness': ['sad', 'depressed', 'unhappy', 'miserable', 'upset', 'disappointed', 'heartbroken', 'grief'],
            'anger': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'frustrated', 'outraged', 'livid'],
            'fear': ['afraid', 'scared', 'terrified', 'worried', 'anxious', 'nervous', 'frightened', 'panicked'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'stunned', 'unexpected', 'wow'],
            'disgust': ['disgusted', 'revolted', 'sickened', 'repulsed', 'gross', 'nasty', 'horrible'],
            'love': ['love', 'adore', 'cherish', 'affection', 'romantic', 'passionate', 'devoted'],
            'gratitude': ['thankful', 'grateful', 'appreciate', 'blessed', 'thank you', 'thanks'],
            'excitement': ['excited', 'thrilled', 'pumped', 'energized', 'enthusiastic', 'eager'],
            'optimism': ['hopeful', 'optimistic', 'positive', 'confident', 'encouraged', 'upbeat'],
            'pride': ['proud', 'accomplished', 'achievement', 'success', 'victory', 'triumph'],
            'relief': ['relieved', 'relaxed', 'calm', 'peaceful', 'at ease', 'comfortable'],
            'curiosity': ['curious', 'interested', 'wondering', 'intrigued', 'fascinated', 'question'],
            'confusion': ['confused', 'puzzled', 'uncertain', 'unsure', 'doubtful', 'perplexed'],
            'embarrassment': ['embarrassed', 'ashamed', 'humiliated', 'mortified', 'awkward'],
            'remorse': ['sorry', 'regret', 'remorseful', 'guilty', 'apologetic', 'repentant'],
            'caring': ['care', 'concerned', 'worried about', 'supportive', 'helpful', 'kind'],
            'approval': ['approve', 'agree', 'support', 'like', 'good', 'excellent', 'perfect'],
            'disapproval': ['disapprove', 'disagree', 'against', 'bad', 'terrible', 'awful'],
            'desire': ['want', 'desire', 'wish', 'hope', 'dream', 'aspire', 'long for'],
            'disappointment': ['disappointed', 'let down', 'dissatisfied', 'unfulfilled', 'frustrated'],
            'annoyance': ['annoyed', 'irritated', 'bothered', 'frustrated', 'aggravated', 'exasperated'],
            'admiration': ['admire', 'respect', 'impressed', 'inspired', 'awe', 'reverence'],
            'amusement': ['amused', 'entertained', 'funny', 'humorous', 'hilarious', 'laugh'],
            'realization': ['realize', 'understand', 'comprehend', 'grasp', 'see', 'recognize'],
            'nervousness': ['nervous', 'anxious', 'tense', 'jittery', 'uneasy', 'restless']
        }
        
        self._load_model()
    
    def _load_model(self):
        """Load the pre-trained model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.model_name}")
            logger.info(f"Using device: {self.device}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            ).to(self.device)
            
            # Create pipeline for easier inference
            self.classifier = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == 'cuda' else -1,
                return_all_scores=True
            )
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text to improve emotion detection.
        
        Args:
            text: Input text
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation that might interfere with emotion detection
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Clean up
        text = text.strip()
        
        return text
    
    def _boost_emotion_detection(self, text: str, predictions: List[Dict]) -> List[Dict]:
        """
        Boost emotion detection based on keywords and context.
        
        Args:
            text: Input text
            predictions: Raw model predictions
            
        Returns:
            Boosted predictions
        """
        text_lower = text.lower()
        
        # Check for emotional keywords
        detected_emotions = []
        for emotion, keywords in self.emotion_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    detected_emotions.append(emotion)
                    break
        
        # Boost scores for detected emotions
        boosted_predictions = predictions.copy()
        for pred in boosted_predictions:
            if pred['label'] in detected_emotions:
                # Boost the score by 20%
                pred['score'] = min(1.0, pred['score'] * 1.2)
        
        return boosted_predictions
    
    def classify_text(self, text: str, top_k: int = 3) -> List[Dict]:
        """
        Classify the emotion of a given text.
        
        Args:
            text: Input text to classify
            top_k: Number of top emotions to return
            
        Returns:
            List of dictionaries with emotion labels and scores
        """
        if not text.strip():
            return [{'label': 'neutral', 'score': 1.0}]
        
        try:
            # Preprocess text
            processed_text = self._preprocess_text(text)
            
            # Get predictions
            predictions = self.classifier(processed_text)
            
            # Extract scores and labels
            scores = predictions[0]
            
            # Boost emotion detection based on keywords
            boosted_scores = self._boost_emotion_detection(text, scores)
            
            # Filter out very low confidence predictions
            filtered_scores = [
                score for score in boosted_scores 
                if score['score'] >= self.confidence_threshold or score['label'] == 'neutral'
            ]
            
            # If no emotions meet threshold, include the highest scoring ones
            if len(filtered_scores) <= 1:
                filtered_scores = boosted_scores
            
            # Sort by score and get top_k
            sorted_scores = sorted(filtered_scores, key=lambda x: x['score'], reverse=True)[:top_k]
            
            # If the highest score is still very low, try to find more emotional content
            if sorted_scores[0]['score'] < 0.2 and sorted_scores[0]['label'] == 'neutral':
                # Look for any emotion with a reasonable score
                for score in boosted_scores:
                    if score['label'] != 'neutral' and score['score'] > 0.1:
                        sorted_scores[0] = score
                        break
            
            return sorted_scores
            
        except Exception as e:
            logger.error(f"Error classifying text: {e}")
            return [{'label': 'neutral', 'score': 1.0}]
    
    def classify_batch(self, texts: List[str], top_k: int = 3) -> List[List[Dict]]:
        """
        Classify emotions for a batch of texts.
        
        Args:
            texts: List of texts to classify
            top_k: Number of top emotions to return per text
            
        Returns:
            List of classification results for each text
        """
        results = []
        for text in texts:
            result = self.classify_text(text, top_k)
            results.append(result)
        return results
    
    def get_primary_emotion(self, text: str) -> Tuple[str, float]:
        """
        Get the primary (most likely) emotion for a text.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (emotion_label, confidence_score)
        """
        predictions = self.classify_text(text, top_k=1)
        return predictions[0]['label'], predictions[0]['score']
    
    def get_emotion_vector(self, text: str) -> np.ndarray:
        """
        Get the full emotion probability vector for a text.
        
        Args:
            text: Input text
            
        Returns:
            Numpy array of emotion probabilities
        """
        predictions = self.classify_text(text, top_k=len(self.emotion_labels))
        
        # Create a vector with all emotion scores
        emotion_vector = np.zeros(len(self.emotion_labels))
        for pred in predictions:
            label = pred['label']
            if label in self.emotion_labels:
                idx = self.emotion_labels.index(label)
                emotion_vector[idx] = pred['score']
        
        return emotion_vector
    
    def get_emotion_intensity(self, text: str) -> float:
        """
        Calculate the overall emotional intensity of a text.
        
        Args:
            text: Input text
            
        Returns:
            Float representing emotional intensity (0-1)
        """
        emotion_vector = self.get_emotion_vector(text)
        # Remove neutral emotion from intensity calculation
        non_neutral_emotions = emotion_vector[:-1]  # Exclude 'neutral'
        return np.max(non_neutral_emotions)
    
    def is_emotional_shift(self, text1: str, text2: str, threshold: float = 0.3) -> bool:
        """
        Detect if there's a significant emotional shift between two texts.
        
        Args:
            text1: First text
            text2: Second text
            threshold: Minimum difference to consider as a shift
            
        Returns:
            Boolean indicating if there's a significant shift
        """
        emotion1 = self.get_primary_emotion(text1)
        emotion2 = self.get_primary_emotion(text2)
        
        # Check if emotions are different
        if emotion1[0] != emotion2[0]:
            # Calculate confidence difference
            confidence_diff = abs(emotion1[1] - emotion2[1])
            return confidence_diff > threshold
        
        return False
    
    def get_available_models(self) -> List[str]:
        """
        Get a list of available pre-trained emotion classification models.
        
        Returns:
            List of model names
        """
        return [
            "SamLowe/roberta-base-go_emotions",
            "j-hartmann/emotion-english-distilroberta-base",
            "bhadresh-savani/bert-base-uncased-emotion",
            "cardiffnlp/twitter-roberta-base-emotion"
        ]


class EmotionAnalyzer:
    """
    High-level emotion analysis wrapper with additional features.
    """
    
    def __init__(self, model_name: str = "SamLowe/roberta-base-go_emotions"):
        """
        Initialize the emotion analyzer.
        
        Args:
            model_name: Name of the pre-trained model to use
        """
        self.classifier = EmotionClassifier(model_name)
        
        # Emotion categories for grouping
        self.positive_emotions = ['joy', 'excitement', 'gratitude', 'love', 'optimism', 'pride', 'relief', 'amusement', 'admiration', 'approval', 'caring', 'curiosity', 'desire']
        self.negative_emotions = ['anger', 'annoyance', 'disappointment', 'disapproval', 'disgust', 'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness']
        self.neutral_emotions = ['neutral', 'confusion', 'realization', 'surprise']
    
    def analyze_conversation_turn(self, text: str) -> Dict:
        """
        Comprehensive analysis of a single conversation turn.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with detailed emotion analysis
        """
        # Get primary emotion
        primary_emotion, confidence = self.classifier.get_primary_emotion(text)
        
        # Get top emotions
        top_emotions = self.classifier.classify_text(text, top_k=3)
        
        # Get emotion vector
        emotion_vector = self.classifier.get_emotion_vector(text)
        
        # Calculate intensity
        intensity = self.classifier.get_emotion_intensity(text)
        
        # Determine emotion category
        if primary_emotion in self.positive_emotions:
            category = 'positive'
        elif primary_emotion in self.negative_emotions:
            category = 'negative'
        else:
            category = 'neutral'
        
        return {
            'text': text,
            'primary_emotion': primary_emotion,
            'confidence': confidence,
            'top_emotions': top_emotions,
            'emotion_vector': emotion_vector,
            'intensity': intensity,
            'category': category,
            'emotion_labels': self.classifier.emotion_labels
        }
    
    def detect_emotional_shifts(self, texts: List[str], threshold: float = 0.3) -> List[Dict]:
        """
        Detect emotional shifts in a sequence of texts.
        
        Args:
            texts: List of texts in conversation order
            threshold: Threshold for detecting shifts
            
        Returns:
            List of shift detection results
        """
        shifts = []
        
        for i in range(1, len(texts)):
            text1, text2 = texts[i-1], texts[i]
            
            if self.classifier.is_emotional_shift(text1, text2, threshold):
                analysis1 = self.analyze_conversation_turn(text1)
                analysis2 = self.analyze_conversation_turn(text2)
                
                shift_info = {
                    'turn_index': i,
                    'from_text': text1,
                    'to_text': text2,
                    'from_emotion': analysis1['primary_emotion'],
                    'to_emotion': analysis2['primary_emotion'],
                    'from_confidence': analysis1['confidence'],
                    'to_confidence': analysis2['confidence'],
                    'from_category': analysis1['category'],
                    'to_category': analysis2['category'],
                    'shift_magnitude': abs(analysis1['confidence'] - analysis2['confidence'])
                }
                
                shifts.append(shift_info)
        
        return shifts 