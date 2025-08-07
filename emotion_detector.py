"""
Main Emotion Detector Class
Orchestrates all components for analyzing conversations and detecting emotional shifts
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging

from models.emotion_classifier import EmotionAnalyzer
from models.shift_detector import ConversationAnalyzer, ShiftDetector
from utils.text_processor import TextProcessor
from utils.speaker_diarization import SpeakerDiarizer
from utils.visualization import EmotionVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmotionShiftDetector:
    """
    Main class for detecting emotional shifts in conversations.
    Orchestrates all components: text processing, emotion classification, 
    shift detection, and visualization.
    """
    
    def __init__(self, model_name: str = "SamLowe/roberta-base-go_emotions", confidence_threshold: float = 0.15):
        """
        Initialize the emotion shift detector.
        
        Args:
            model_name: Name of the pre-trained model to use
            confidence_threshold: Minimum confidence to consider an emotion
        """
        self.model_name = model_name
        
        # Initialize components
        self.emotion_analyzer = EmotionAnalyzer(model_name)
        self.emotion_analyzer.classifier.confidence_threshold = confidence_threshold
        self.text_processor = TextProcessor()
        self.speaker_diarizer = SpeakerDiarizer()
        self.shift_detector = ShiftDetector()
        self.conversation_analyzer = ConversationAnalyzer(self.shift_detector)
        self.visualizer = EmotionVisualizer()
        
        logger.info(f"EmotionShiftDetector initialized with model: {model_name} and confidence threshold: {confidence_threshold}")
    
    def analyze_conversation(self, conversation_text: str, 
                           detect_shifts: bool = True,
                           normalize_speakers: bool = True) -> Dict:
        """
        Analyze a conversation for emotions and shifts.
        
        Args:
            conversation_text: Raw conversation text
            detect_shifts: Whether to detect emotional shifts
            normalize_speakers: Whether to normalize speaker names
            
        Returns:
            Dictionary with complete analysis results
        """
        logger.info("Starting conversation analysis...")
        
        # Step 1: Process and split conversation
        logger.info("Processing conversation text...")
        turns = self.text_processor.split_conversation(conversation_text)
        
        if not turns:
            logger.warning("No valid conversation turns found")
            return self._create_empty_result()
        
        # Step 2: Speaker diarization
        logger.info("Performing speaker diarization...")
        if normalize_speakers:
            turns = self.speaker_diarizer.normalize_speaker_names(turns)
        
        speaker_analysis = self.speaker_diarizer.analyze_speaker_patterns(turns)
        speaker_stats = self.speaker_diarizer.get_speaker_statistics(turns)
        
        # Step 3: Emotion analysis for each turn
        logger.info("Analyzing emotions for each turn...")
        emotion_results = []
        for i, turn in enumerate(turns):
            logger.info(f"Analyzing turn {i+1}/{len(turns)}")
            
            # Analyze emotion
            emotion_analysis = self.emotion_analyzer.analyze_conversation_turn(
                turn['message']
            )
            
            # Add turn metadata
            emotion_analysis.update({
                'turn_index': i,
                'speaker': turn.get('speaker'),
                'timestamp': turn.get('timestamp'),
                'original_message': turn.get('original_line', turn['message'])
            })
            
            emotion_results.append(emotion_analysis)
        
        # Step 4: Shift detection
        shifts = []
        if detect_shifts and len(emotion_results) > 1:
            logger.info("Detecting emotional shifts...")
            shifts = self.shift_detector.detect_shifts_combined(emotion_results)
        
        # Step 5: Conversation flow analysis
        logger.info("Analyzing conversation flow...")
        flow_analysis = self.conversation_analyzer.analyze_conversation_flow(emotion_results)
        
        # Step 6: Compile results
        result = {
            'conversation_info': {
                'total_turns': len(turns),
                'format_detected': self.text_processor.detect_conversation_format(conversation_text),
                'model_used': self.model_name
            },
            'speaker_analysis': speaker_analysis,
            'speaker_statistics': speaker_stats,
            'emotion_analysis': emotion_results,
            'shifts': shifts,
            'flow_analysis': flow_analysis,
            'summary': self._create_summary(emotion_results, shifts, speaker_stats)
        }
        
        logger.info("Conversation analysis completed successfully")
        return result
    
    def analyze_conversation_file(self, file_path: str, 
                                detect_shifts: bool = True,
                                normalize_speakers: bool = True) -> Dict:
        """
        Analyze a conversation from a file.
        
        Args:
            file_path: Path to the conversation file
            detect_shifts: Whether to detect emotional shifts
            normalize_speakers: Whether to normalize speaker names
            
        Returns:
            Dictionary with complete analysis results
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                conversation_text = f.read()
            
            result = self.analyze_conversation(conversation_text, detect_shifts, normalize_speakers)
            result['file_info'] = {
                'file_path': file_path,
                'file_size': os.path.getsize(file_path),
                'file_name': os.path.basename(file_path)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return self._create_error_result(str(e))
    
    def visualize_results(self, analysis_results: Dict, 
                         output_dir: str = "plots",
                         save_plots: bool = True) -> Dict:
        """
        Create visualizations for the analysis results.
        
        Args:
            analysis_results: Results from analyze_conversation
            output_dir: Directory to save plots
            save_plots: Whether to save plots to files
            
        Returns:
            Dictionary with plot objects and file paths
        """
        logger.info("Creating visualizations...")
        
        emotion_results = analysis_results.get('emotion_analysis', [])
        shifts = analysis_results.get('shifts', [])
        
        if not emotion_results:
            logger.warning("No emotion analysis results to visualize")
            return {}
        
        # Create plots
        plots = {
            'timeline': self.visualizer.create_emotion_timeline(emotion_results),
            'heatmap': self.visualizer.create_emotion_heatmap(emotion_results),
            'intensity': self.visualizer.create_intensity_chart(emotion_results),
            'distribution': self.visualizer.create_emotion_distribution_pie(emotion_results),
            'transitions': self.visualizer.create_category_transition_matrix(emotion_results),
            'dashboard': self.visualizer.create_comprehensive_dashboard(emotion_results, shifts)
        }
        
        if shifts:
            plots['shifts'] = self.visualizer.create_shift_detection_chart(emotion_results, shifts)
        
        # Save plots if requested
        saved_files = {}
        if save_plots:
            saved_files = self.visualizer.save_plots(emotion_results, shifts, output_dir)
        
        return {
            'plots': plots,
            'saved_files': saved_files
        }
    
    def generate_report(self, analysis_results: Dict, 
                       output_file: Optional[str] = None) -> str:
        """
        Generate a comprehensive text report of the analysis.
        
        Args:
            analysis_results: Results from analyze_conversation
            output_file: Optional file path to save the report
            
        Returns:
            Report text
        """
        logger.info("Generating analysis report...")
        
        emotion_results = analysis_results.get('emotion_analysis', [])
        shifts = analysis_results.get('shifts', [])
        speaker_stats = analysis_results.get('speaker_statistics', {})
        flow_analysis = analysis_results.get('flow_analysis', {})
        
        # Build report
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("EMOTION SHIFT DETECTION REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Conversation overview
        report_lines.append("CONVERSATION OVERVIEW")
        report_lines.append("-" * 30)
        report_lines.append(f"Total turns: {len(emotion_results)}")
        report_lines.append(f"Model used: {analysis_results.get('conversation_info', {}).get('model_used', 'Unknown')}")
        report_lines.append(f"Format detected: {analysis_results.get('conversation_info', {}).get('format_detected', 'Unknown')}")
        report_lines.append("")
        
        # Speaker analysis
        if speaker_stats:
            report_lines.append("SPEAKER ANALYSIS")
            report_lines.append("-" * 30)
            report_lines.append(f"Unique speakers: {speaker_stats.get('unique_speakers', 0)}")
            report_lines.append(f"Dominant speaker: {speaker_stats.get('speaker_ranking', [['Unknown', 0]])[0][0]}")
            report_lines.append("")
        
        # Emotion summary
        if emotion_results:
            report_lines.append("EMOTION SUMMARY")
            report_lines.append("-" * 30)
            
            # Most common emotions
            emotion_counts = {}
            for result in emotion_results:
                emotion = result['primary_emotion']
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            
            most_common = sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)
            report_lines.append("Most common emotions:")
            for emotion, count in most_common[:5]:
                percentage = (count / len(emotion_results)) * 100
                report_lines.append(f"  {emotion}: {count} times ({percentage:.1f}%)")
            report_lines.append("")
        
        # Shift analysis
        if shifts:
            report_lines.append("EMOTIONAL SHIFTS DETECTED")
            report_lines.append("-" * 30)
            report_lines.append(f"Total shifts: {len(shifts)}")
            
            for i, shift in enumerate(shifts[:5]):  # Show top 5 shifts
                report_lines.append(f"Shift {i+1} (Turn {shift['index']}):")
                report_lines.append(f"  Methods: {', '.join(shift.get('methods', []))}")
                report_lines.append(f"  Score: {shift.get('combined_score', 0):.3f}")
                report_lines.append("")
        
        # Flow analysis
        if flow_analysis:
            report_lines.append("CONVERSATION FLOW")
            report_lines.append("-" * 30)
            
            intensity_trend = flow_analysis.get('intensity_trend', {})
            if intensity_trend:
                report_lines.append(f"Intensity trend: {intensity_trend.get('trend', 'Unknown')}")
                report_lines.append(f"Average confidence: {flow_analysis.get('avg_confidence', 0):.3f}")
                report_lines.append("")
        
        # Detailed turn analysis
        report_lines.append("DETAILED TURN ANALYSIS")
        report_lines.append("-" * 30)
        
        for i, result in enumerate(emotion_results[:10]):  # Show first 10 turns
            speaker = result.get('speaker', 'Unknown')
            emotion = result['primary_emotion']
            confidence = result['confidence']
            intensity = result['intensity']
            
            report_lines.append(f"Turn {i+1} ({speaker}):")
            report_lines.append(f"  Emotion: {emotion} (confidence: {confidence:.3f})")
            report_lines.append(f"  Intensity: {intensity:.3f}")
            report_lines.append("")
        
        if len(emotion_results) > 10:
            report_lines.append(f"... and {len(emotion_results) - 10} more turns")
            report_lines.append("")
        
        report_lines.append("=" * 60)
        report_lines.append("Report generated by Emotion Shift Detector")
        report_lines.append("=" * 60)
        
        report_text = "\n".join(report_lines)
        
        # Save to file if requested
        if output_file:
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(report_text)
                logger.info(f"Report saved to {output_file}")
            except Exception as e:
                logger.error(f"Error saving report to {output_file}: {e}")
        
        return report_text
    
    def save_results(self, analysis_results: Dict, output_dir: str = "results") -> Dict[str, str]:
        """
        Save analysis results to files.
        
        Args:
            analysis_results: Results from analyze_conversation
            output_dir: Directory to save results
            
        Returns:
            Dictionary mapping file types to file paths
        """
        logger.info(f"Saving results to {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = {}
        
        # Save JSON results
        json_file = os.path.join(output_dir, "analysis_results.json")
        try:
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(analysis_results, f, indent=2, default=str)
            saved_files['json'] = json_file
        except Exception as e:
            logger.error(f"Error saving JSON results: {e}")
        
        # Generate and save report
        report_file = os.path.join(output_dir, "analysis_report.txt")
        try:
            self.generate_report(analysis_results, report_file)
            saved_files['report'] = report_file
        except Exception as e:
            logger.error(f"Error saving report: {e}")
        
        # Create visualizations
        try:
            plot_files = self.visualize_results(analysis_results, output_dir)
            saved_files.update(plot_files.get('saved_files', {}))
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
        
        logger.info(f"Results saved to {output_dir}")
        return saved_files
    
    def _create_empty_result(self) -> Dict:
        """Create an empty result structure."""
        return {
            'conversation_info': {
                'total_turns': 0,
                'format_detected': 'unknown',
                'model_used': self.model_name
            },
            'speaker_analysis': {},
            'speaker_statistics': {},
            'emotion_analysis': [],
            'shifts': [],
            'flow_analysis': {},
            'summary': {
                'status': 'no_data',
                'message': 'No valid conversation data found'
            }
        }
    
    def _create_error_result(self, error_message: str) -> Dict:
        """Create an error result structure."""
        return {
            'conversation_info': {
                'total_turns': 0,
                'format_detected': 'error',
                'model_used': self.model_name
            },
            'speaker_analysis': {},
            'speaker_statistics': {},
            'emotion_analysis': [],
            'shifts': [],
            'flow_analysis': {},
            'summary': {
                'status': 'error',
                'message': error_message
            }
        }
    
    def _create_summary(self, emotion_results: List[Dict], 
                       shifts: List[Dict], 
                       speaker_stats: Dict) -> Dict:
        """Create a summary of the analysis results."""
        if not emotion_results:
            return {
                'status': 'no_data',
                'message': 'No emotion analysis results available'
            }
        
        # Calculate summary statistics
        total_turns = len(emotion_results)
        unique_emotions = len(set(result['primary_emotion'] for result in emotion_results))
        avg_confidence = sum(result['confidence'] for result in emotion_results) / total_turns
        avg_intensity = sum(result['intensity'] for result in emotion_results) / total_turns
        
        # Most common emotion
        emotion_counts = {}
        for result in emotion_results:
            emotion = result['primary_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        most_common_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0]
        
        return {
            'status': 'success',
            'total_turns': total_turns,
            'unique_emotions': unique_emotions,
            'total_shifts': len(shifts),
            'avg_confidence': avg_confidence,
            'avg_intensity': avg_intensity,
            'most_common_emotion': most_common_emotion,
            'unique_speakers': speaker_stats.get('unique_speakers', 0),
            'message': f"Successfully analyzed {total_turns} turns with {len(shifts)} emotional shifts detected"
        } 