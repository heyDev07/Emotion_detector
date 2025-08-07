"""
Emotional Shift Detection Algorithms
Advanced algorithms for detecting and analyzing emotional shifts in conversations
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

class ShiftDetector:
    """
    Advanced emotional shift detection using multiple algorithms and metrics.
    """
    
    def __init__(self, window_size: int = 3, threshold: float = 0.3):
        """
        Initialize the shift detector.
        
        Args:
            window_size: Size of the sliding window for shift detection
            threshold: Threshold for detecting significant shifts
        """
        self.window_size = window_size
        self.threshold = threshold
        self.scaler = StandardScaler()
    
    def detect_shifts_by_emotion_change(self, emotion_vectors: List[np.ndarray]) -> List[Dict]:
        """
        Detect shifts based on changes in emotion vectors.
        
        Args:
            emotion_vectors: List of emotion probability vectors
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        for i in range(1, len(emotion_vectors)):
            vec1 = emotion_vectors[i-1]
            vec2 = emotion_vectors[i]
            
            # Calculate cosine distance
            similarity = cosine_similarity([vec1], [vec2])[0][0]
            distance = 1 - similarity
            
            if distance > self.threshold:
                shifts.append({
                    'index': i,
                    'distance': distance,
                    'method': 'cosine_distance',
                    'from_vector': vec1,
                    'to_vector': vec2
                })
        
        return shifts
    
    def detect_shifts_by_intensity_change(self, intensities: List[float]) -> List[Dict]:
        """
        Detect shifts based on changes in emotional intensity.
        
        Args:
            intensities: List of emotional intensity values
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        for i in range(1, len(intensities)):
            intensity_change = abs(intensities[i] - intensities[i-1])
            
            if intensity_change > self.threshold:
                shifts.append({
                    'index': i,
                    'intensity_change': intensity_change,
                    'method': 'intensity_change',
                    'from_intensity': intensities[i-1],
                    'to_intensity': intensities[i]
                })
        
        return shifts
    
    def detect_shifts_by_rolling_variance(self, emotion_vectors: List[np.ndarray]) -> List[Dict]:
        """
        Detect shifts using rolling variance analysis.
        
        Args:
            emotion_vectors: List of emotion probability vectors
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        if len(emotion_vectors) < self.window_size:
            return shifts
        
        # Calculate rolling variance
        for i in range(self.window_size, len(emotion_vectors)):
            window = emotion_vectors[i-self.window_size:i]
            
            # Calculate variance for each emotion dimension
            window_array = np.array(window)
            variances = np.var(window_array, axis=0)
            max_variance = np.max(variances)
            
            if max_variance > self.threshold:
                shifts.append({
                    'index': i,
                    'variance': max_variance,
                    'method': 'rolling_variance',
                    'window_start': i - self.window_size,
                    'window_end': i
                })
        
        return shifts
    
    def detect_shifts_by_primary_emotion_change(self, primary_emotions: List[str]) -> List[Dict]:
        """
        Detect shifts based on changes in primary emotion labels.
        
        Args:
            primary_emotions: List of primary emotion labels
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        for i in range(1, len(primary_emotions)):
            if primary_emotions[i] != primary_emotions[i-1]:
                shifts.append({
                    'index': i,
                    'method': 'primary_emotion_change',
                    'from_emotion': primary_emotions[i-1],
                    'to_emotion': primary_emotions[i]
                })
        
        return shifts
    
    def detect_shifts_by_category_change(self, categories: List[str]) -> List[Dict]:
        """
        Detect shifts based on changes in emotion categories (positive/negative/neutral).
        
        Args:
            categories: List of emotion categories
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        for i in range(1, len(categories)):
            if categories[i] != categories[i-1]:
                shifts.append({
                    'index': i,
                    'method': 'category_change',
                    'from_category': categories[i-1],
                    'to_category': categories[i]
                })
        
        return shifts
    
    def detect_shifts_by_confidence_drop(self, confidences: List[float]) -> List[Dict]:
        """
        Detect shifts based on significant drops in confidence scores.
        
        Args:
            confidences: List of confidence scores
            
        Returns:
            List of detected shifts
        """
        shifts = []
        
        for i in range(1, len(confidences)):
            confidence_drop = confidences[i-1] - confidences[i]
            
            if confidence_drop > self.threshold:
                shifts.append({
                    'index': i,
                    'confidence_drop': confidence_drop,
                    'method': 'confidence_drop',
                    'from_confidence': confidences[i-1],
                    'to_confidence': confidences[i]
                })
        
        return shifts
    
    def detect_shifts_combined(self, analysis_results: List[Dict]) -> List[Dict]:
        """
        Combined shift detection using multiple methods.
        
        Args:
            analysis_results: List of emotion analysis results
            
        Returns:
            List of detected shifts with combined scores
        """
        # Extract data from analysis results
        emotion_vectors = [result['emotion_vector'] for result in analysis_results]
        intensities = [result['intensity'] for result in analysis_results]
        primary_emotions = [result['primary_emotion'] for result in analysis_results]
        categories = [result['category'] for result in analysis_results]
        confidences = [result['confidence'] for result in analysis_results]
        
        # Detect shifts using different methods
        shifts_by_emotion = self.detect_shifts_by_emotion_change(emotion_vectors)
        shifts_by_intensity = self.detect_shifts_by_intensity_change(intensities)
        shifts_by_variance = self.detect_shifts_by_rolling_variance(emotion_vectors)
        shifts_by_primary = self.detect_shifts_by_primary_emotion_change(primary_emotions)
        shifts_by_category = self.detect_shifts_by_category_change(categories)
        shifts_by_confidence = self.detect_shifts_by_confidence_drop(confidences)
        
        # Combine all shifts
        all_shifts = {}
        
        for shift in shifts_by_emotion + shifts_by_intensity + shifts_by_variance + \
                    shifts_by_primary + shifts_by_category + shifts_by_confidence:
            idx = shift['index']
            
            if idx not in all_shifts:
                all_shifts[idx] = {
                    'index': idx,
                    'methods': [],
                    'scores': [],
                    'details': {}
                }
            
            all_shifts[idx]['methods'].append(shift['method'])
            all_shifts[idx]['details'][shift['method']] = shift
        
        # Calculate combined scores
        for idx, shift_info in all_shifts.items():
            # Count how many methods detected this shift
            method_count = len(shift_info['methods'])
            
            # Calculate average score based on method-specific metrics
            scores = []
            for method in shift_info['methods']:
                details = shift_info['details'][method]
                if 'distance' in details:
                    scores.append(details['distance'])
                elif 'intensity_change' in details:
                    scores.append(details['intensity_change'])
                elif 'variance' in details:
                    scores.append(details['variance'])
                elif 'confidence_drop' in details:
                    scores.append(details['confidence_drop'])
                else:
                    scores.append(1.0)  # Binary detection
            
            shift_info['combined_score'] = np.mean(scores) * method_count
            shift_info['method_count'] = method_count
        
        # Sort by combined score and return top shifts
        sorted_shifts = sorted(all_shifts.values(), 
                             key=lambda x: x['combined_score'], 
                             reverse=True)
        
        return sorted_shifts
    
    def get_shift_statistics(self, shifts: List[Dict]) -> Dict:
        """
        Calculate statistics about detected shifts.
        
        Args:
            shifts: List of detected shifts
            
        Returns:
            Dictionary with shift statistics
        """
        if not shifts:
            return {
                'total_shifts': 0,
                'avg_shift_score': 0,
                'shift_frequency': 0,
                'method_distribution': {},
                'most_common_methods': []
            }
        
        # Basic statistics
        total_shifts = len(shifts)
        avg_score = np.mean([shift.get('combined_score', 0) for shift in shifts])
        
        # Method distribution
        method_counts = {}
        for shift in shifts:
            for method in shift.get('methods', []):
                method_counts[method] = method_counts.get(method, 0) + 1
        
        # Most common methods
        most_common = sorted(method_counts.items(), 
                           key=lambda x: x[1], 
                           reverse=True)[:3]
        
        return {
            'total_shifts': total_shifts,
            'avg_shift_score': avg_score,
            'shift_frequency': total_shifts / max(1, len(shifts)),
            'method_distribution': method_counts,
            'most_common_methods': most_common
        }


class ConversationAnalyzer:
    """
    High-level conversation analysis with shift detection.
    """
    
    def __init__(self, shift_detector: Optional[ShiftDetector] = None):
        """
        Initialize the conversation analyzer.
        
        Args:
            shift_detector: Optional custom shift detector
        """
        self.shift_detector = shift_detector or ShiftDetector()
    
    def analyze_conversation_flow(self, analysis_results: List[Dict]) -> Dict:
        """
        Analyze the overall flow and patterns in a conversation.
        
        Args:
            analysis_results: List of emotion analysis results
            
        Returns:
            Dictionary with conversation flow analysis
        """
        if not analysis_results:
            return {}
        
        # Extract data
        emotions = [result['primary_emotion'] for result in analysis_results]
        categories = [result['category'] for result in analysis_results]
        intensities = [result['intensity'] for result in analysis_results]
        confidences = [result['confidence'] for result in analysis_results]
        
        # Detect shifts
        shifts = self.shift_detector.detect_shifts_combined(analysis_results)
        shift_stats = self.shift_detector.get_shift_statistics(shifts)
        
        # Calculate flow metrics
        emotion_transitions = self._calculate_emotion_transitions(emotions)
        category_transitions = self._calculate_category_transitions(categories)
        intensity_trend = self._calculate_intensity_trend(intensities)
        
        return {
            'total_turns': len(analysis_results),
            'shifts': shifts,
            'shift_statistics': shift_stats,
            'emotion_transitions': emotion_transitions,
            'category_transitions': category_transitions,
            'intensity_trend': intensity_trend,
            'avg_confidence': np.mean(confidences),
            'emotion_distribution': self._calculate_emotion_distribution(emotions),
            'category_distribution': self._calculate_category_distribution(categories)
        }
    
    def _calculate_emotion_transitions(self, emotions: List[str]) -> Dict:
        """Calculate transition probabilities between emotions."""
        transitions = {}
        
        for i in range(1, len(emotions)):
            from_emotion = emotions[i-1]
            to_emotion = emotions[i]
            
            if from_emotion not in transitions:
                transitions[from_emotion] = {}
            
            if to_emotion not in transitions[from_emotion]:
                transitions[from_emotion][to_emotion] = 0
            
            transitions[from_emotion][to_emotion] += 1
        
        return transitions
    
    def _calculate_category_transitions(self, categories: List[str]) -> Dict:
        """Calculate transition probabilities between emotion categories."""
        transitions = {}
        
        for i in range(1, len(categories)):
            from_category = categories[i-1]
            to_category = categories[i]
            
            if from_category not in transitions:
                transitions[from_category] = {}
            
            if to_category not in transitions[from_category]:
                transitions[from_category][to_category] = 0
            
            transitions[from_category][to_category] += 1
        
        return transitions
    
    def _calculate_intensity_trend(self, intensities: List[float]) -> Dict:
        """Calculate the trend in emotional intensity."""
        if len(intensities) < 2:
            return {'trend': 'stable', 'slope': 0}
        
        # Calculate linear trend
        x = np.arange(len(intensities))
        slope = np.polyfit(x, intensities, 1)[0]
        
        if slope > 0.01:
            trend = 'increasing'
        elif slope < -0.01:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'slope': slope,
            'start_intensity': intensities[0],
            'end_intensity': intensities[-1],
            'max_intensity': max(intensities),
            'min_intensity': min(intensities)
        }
    
    def _calculate_emotion_distribution(self, emotions: List[str]) -> Dict:
        """Calculate the distribution of emotions in the conversation."""
        distribution = {}
        total = len(emotions)
        
        for emotion in emotions:
            distribution[emotion] = distribution.get(emotion, 0) + 1
        
        # Convert to percentages
        for emotion in distribution:
            distribution[emotion] = distribution[emotion] / total
        
        return distribution
    
    def _calculate_category_distribution(self, categories: List[str]) -> Dict:
        """Calculate the distribution of emotion categories in the conversation."""
        distribution = {}
        total = len(categories)
        
        for category in categories:
            distribution[category] = distribution.get(category, 0) + 1
        
        # Convert to percentages
        for category in distribution:
            distribution[category] = distribution[category] / total
        
        return distribution 