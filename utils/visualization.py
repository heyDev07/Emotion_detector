"""
Visualization Utilities
Functions for creating interactive charts and plots for emotion analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging

# Set style for matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

logger = logging.getLogger(__name__)

class EmotionVisualizer:
    """
    Visualization tools for emotion analysis results.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the emotion visualizer.
        
        Args:
            figsize: Default figure size for matplotlib plots
        """
        self.figsize = figsize
        self.color_map = {
            'positive': '#2E8B57',  # Sea Green
            'negative': '#DC143C',  # Crimson
            'neutral': '#4682B4',   # Steel Blue
            'joy': '#FFD700',       # Gold
            'sadness': '#4169E1',   # Royal Blue
            'anger': '#FF4500',     # Orange Red
            'fear': '#8B0000',      # Dark Red
            'surprise': '#FF69B4',  # Hot Pink
            'disgust': '#228B22',   # Forest Green
            'trust': '#32CD32',     # Lime Green
            'anticipation': '#FFA500',  # Orange
            'admiration': '#9370DB',    # Medium Purple
            'amusement': '#FFB6C1',     # Light Pink
            'annoyance': '#FF6347',     # Tomato
            'approval': '#00CED1',      # Dark Turquoise
            'caring': '#FF1493',        # Deep Pink
            'confusion': '#B0C4DE',     # Light Steel Blue
            'curiosity': '#FFD700',     # Gold
            'desire': '#FF69B4',        # Hot Pink
            'disappointment': '#696969', # Dim Gray
            'disapproval': '#8B0000',   # Dark Red
            'embarrassment': '#FFB6C1', # Light Pink
            'excitement': '#FF4500',    # Orange Red
            'gratitude': '#32CD32',     # Lime Green
            'grief': '#2F4F4F',         # Dark Slate Gray
            'love': '#FF1493',          # Deep Pink
            'nervousness': '#F0E68C',   # Khaki
            'optimism': '#FFD700',      # Gold
            'pride': '#FF6347',         # Tomato
            'realization': '#00CED1',   # Dark Turquoise
            'relief': '#98FB98',        # Pale Green
            'remorse': '#8B0000',       # Dark Red
        }
    
    def create_emotion_timeline(self, analysis_results: List[Dict], 
                              title: str = "Emotion Timeline") -> go.Figure:
        """
        Create an interactive timeline showing emotion progression.
        
        Args:
            analysis_results: List of emotion analysis results
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Extract data
        turns = list(range(len(analysis_results)))
        emotions = [result['primary_emotion'] for result in analysis_results]
        confidences = [result['confidence'] for result in analysis_results]
        intensities = [result['intensity'] for result in analysis_results]
        categories = [result['category'] for result in analysis_results]
        
        # Create color mapping
        colors = [self.color_map.get(emotion, '#808080') for emotion in emotions]
        
        # Create the figure
        fig = go.Figure()
        
        # Add emotion timeline
        fig.add_trace(go.Scatter(
            x=turns,
            y=emotions,
            mode='lines+markers',
            name='Primary Emotion',
            line=dict(color='#333333', width=2),
            marker=dict(
                size=8,
                color=colors,
                line=dict(color='white', width=1)
            ),
            text=[f"Turn {i+1}: {emotion}<br>Confidence: {conf:.2f}" 
                  for i, (emotion, conf) in enumerate(zip(emotions, confidences))],
            hoverinfo='text'
        ))
        
        # Add confidence as a secondary axis
        fig.add_trace(go.Scatter(
            x=turns,
            y=confidences,
            mode='lines',
            name='Confidence',
            yaxis='y2',
            line=dict(color='rgba(100,100,100,0.5)', width=1, dash='dot'),
            hoverinfo='skip'
        ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Conversation Turn",
            yaxis_title="Primary Emotion",
            yaxis2=dict(
                title="Confidence",
                overlaying="y",
                side="right",
                range=[0, 1]
            ),
            hovermode='closest',
            showlegend=True,
            height=500
        )
        
        return fig
    
    def create_emotion_heatmap(self, analysis_results: List[Dict], 
                             title: str = "Emotion Heatmap") -> go.Figure:
        """
        Create an interactive heatmap showing emotion probabilities over time.
        
        Args:
            analysis_results: List of emotion analysis results
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Extract emotion vectors
        emotion_vectors = [result['emotion_vector'] for result in analysis_results]
        emotion_labels = analysis_results[0]['emotion_labels']
        
        # Create DataFrame for heatmap
        df = pd.DataFrame(emotion_vectors, columns=emotion_labels)
        df.index = [f"Turn {i+1}" for i in range(len(analysis_results))]
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=df.values,
            x=emotion_labels,
            y=df.index,
            colorscale='Viridis',
            colorbar=dict(title="Probability"),
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Emotions",
            yaxis_title="Conversation Turn",
            height=400 + len(analysis_results) * 20
        )
        
        return fig
    
    def create_intensity_chart(self, analysis_results: List[Dict], 
                             title: str = "Emotional Intensity Over Time") -> go.Figure:
        """
        Create a chart showing emotional intensity progression.
        
        Args:
            analysis_results: List of emotion analysis results
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Extract data
        turns = list(range(len(analysis_results)))
        intensities = [result['intensity'] for result in analysis_results]
        categories = [result['category'] for result in analysis_results]
        
        # Create color mapping for categories
        category_colors = {
            'positive': '#2E8B57',
            'negative': '#DC143C',
            'neutral': '#4682B4'
        }
        colors = [category_colors.get(cat, '#808080') for cat in categories]
        
        fig = go.Figure()
        
        # Add intensity line
        fig.add_trace(go.Scatter(
            x=turns,
            y=intensities,
            mode='lines+markers',
            name='Emotional Intensity',
            line=dict(color='#333333', width=3),
            marker=dict(
                size=10,
                color=colors,
                line=dict(color='white', width=2)
            ),
            text=[f"Turn {i+1}<br>Intensity: {intensity:.3f}<br>Category: {cat}" 
                  for i, (intensity, cat) in enumerate(zip(intensities, categories))],
            hoverinfo='text'
        ))
        
        # Add threshold lines
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray", 
                     annotation_text="High Intensity Threshold")
        fig.add_hline(y=0.2, line_dash="dash", line_color="lightgray", 
                     annotation_text="Low Intensity Threshold")
        
        fig.update_layout(
            title=title,
            xaxis_title="Conversation Turn",
            yaxis_title="Emotional Intensity",
            yaxis=dict(range=[0, 1]),
            height=400
        )
        
        return fig
    
    def create_shift_detection_chart(self, analysis_results: List[Dict], 
                                   shifts: List[Dict],
                                   title: str = "Emotional Shifts Detection") -> go.Figure:
        """
        Create a chart highlighting detected emotional shifts.
        
        Args:
            analysis_results: List of emotion analysis results
            shifts: List of detected shifts
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Extract data
        turns = list(range(len(analysis_results)))
        emotions = [result['primary_emotion'] for result in analysis_results]
        confidences = [result['confidence'] for result in analysis_results]
        
        # Create the figure
        fig = go.Figure()
        
        # Add emotion progression
        fig.add_trace(go.Scatter(
            x=turns,
            y=emotions,
            mode='lines+markers',
            name='Primary Emotion',
            line=dict(color='#333333', width=2),
            marker=dict(size=8, color='lightblue'),
            text=[f"Turn {i+1}: {emotion}<br>Confidence: {conf:.2f}" 
                  for i, (emotion, conf) in enumerate(zip(emotions, confidences))],
            hoverinfo='text'
        ))
        
        # Add shift markers
        if shifts:
            shift_indices = [shift['index'] for shift in shifts]
            shift_scores = [shift.get('combined_score', 0) for shift in shifts]
            
            fig.add_trace(go.Scatter(
                x=shift_indices,
                y=[emotions[i] for i in shift_indices],
                mode='markers',
                name='Emotional Shifts',
                marker=dict(
                    size=15,
                    color=shift_scores,
                    colorscale='Reds',
                    colorbar=dict(title="Shift Score"),
                    line=dict(color='white', width=2)
                ),
                text=[f"Shift at Turn {shift['index']+1}<br>Score: {shift.get('combined_score', 0):.3f}<br>Methods: {', '.join(shift.get('methods', []))}" 
                      for shift in shifts],
                hoverinfo='text'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Conversation Turn",
            yaxis_title="Primary Emotion",
            height=500
        )
        
        return fig
    
    def create_emotion_distribution_pie(self, analysis_results: List[Dict], 
                                      title: str = "Emotion Distribution") -> go.Figure:
        """
        Create a pie chart showing emotion distribution.
        
        Args:
            analysis_results: List of emotion analysis results
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Count emotions
        emotion_counts = {}
        for result in analysis_results:
            emotion = result['primary_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # Create pie chart
        fig = go.Figure(data=[go.Pie(
            labels=list(emotion_counts.keys()),
            values=list(emotion_counts.values()),
            hole=0.3,
            marker_colors=[self.color_map.get(emotion, '#808080') 
                          for emotion in emotion_counts.keys()]
        )])
        
        fig.update_layout(
            title=title,
            height=400
        )
        
        return fig
    
    def create_category_transition_matrix(self, analysis_results: List[Dict], 
                                        title: str = "Category Transitions") -> go.Figure:
        """
        Create a heatmap showing transitions between emotion categories.
        
        Args:
            analysis_results: List of emotion analysis results
            title: Plot title
            
        Returns:
            Plotly figure object
        """
        if not analysis_results:
            return go.Figure()
        
        # Extract categories
        categories = [result['category'] for result in analysis_results]
        
        # Calculate transition matrix
        unique_categories = list(set(categories))
        transition_matrix = np.zeros((len(unique_categories), len(unique_categories)))
        
        for i in range(1, len(categories)):
            from_idx = unique_categories.index(categories[i-1])
            to_idx = unique_categories.index(categories[i])
            transition_matrix[from_idx][to_idx] += 1
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=transition_matrix,
            x=unique_categories,
            y=unique_categories,
            colorscale='Blues',
            colorbar=dict(title="Transition Count"),
            text=transition_matrix.astype(int),
            texttemplate="%{text}",
            textfont={"size": 12},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="To Category",
            yaxis_title="From Category",
            height=400
        )
        
        return fig
    
    def create_comprehensive_dashboard(self, analysis_results: List[Dict], 
                                     shifts: List[Dict] = None,
                                     title: str = "Emotion Analysis Dashboard") -> go.Figure:
        """
        Create a comprehensive dashboard with multiple charts.
        
        Args:
            analysis_results: List of emotion analysis results
            shifts: List of detected shifts
            title: Dashboard title
            
        Returns:
            Plotly figure object with subplots
        """
        if not analysis_results:
            return go.Figure()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Emotion Timeline', 'Emotional Intensity', 
                          'Emotion Distribution', 'Category Transitions'),
            specs=[[{"secondary_y": True}, {"secondary_y": False}],
                   [{"type": "pie"}, {"type": "heatmap"}]]
        )
        
        # Extract data
        turns = list(range(len(analysis_results)))
        emotions = [result['primary_emotion'] for result in analysis_results]
        confidences = [result['confidence'] for result in analysis_results]
        intensities = [result['intensity'] for result in analysis_results]
        categories = [result['category'] for result in analysis_results]
        
        # 1. Emotion Timeline
        colors = [self.color_map.get(emotion, '#808080') for emotion in emotions]
        fig.add_trace(
            go.Scatter(x=turns, y=emotions, mode='lines+markers',
                      name='Primary Emotion', line=dict(color='#333333', width=2),
                      marker=dict(size=6, color=colors)),
            row=1, col=1
        )
        
        # 2. Emotional Intensity
        category_colors = {'positive': '#2E8B57', 'negative': '#DC143C', 'neutral': '#4682B4'}
        colors = [category_colors.get(cat, '#808080') for cat in categories]
        fig.add_trace(
            go.Scatter(x=turns, y=intensities, mode='lines+markers',
                      name='Intensity', line=dict(color='#333333', width=2),
                      marker=dict(size=6, color=colors)),
            row=1, col=2
        )
        
        # 3. Emotion Distribution
        emotion_counts = {}
        for result in analysis_results:
            emotion = result['primary_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        fig.add_trace(
            go.Pie(labels=list(emotion_counts.keys()), 
                  values=list(emotion_counts.values()),
                  marker_colors=[self.color_map.get(emotion, '#808080') 
                                for emotion in emotion_counts.keys()]),
            row=2, col=1
        )
        
        # 4. Category Transitions
        unique_categories = list(set(categories))
        transition_matrix = np.zeros((len(unique_categories), len(unique_categories)))
        
        for i in range(1, len(categories)):
            from_idx = unique_categories.index(categories[i-1])
            to_idx = unique_categories.index(categories[i])
            transition_matrix[from_idx][to_idx] += 1
        
        fig.add_trace(
            go.Heatmap(z=transition_matrix, x=unique_categories, y=unique_categories,
                      colorscale='Blues'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=title,
            height=800,
            showlegend=False
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Turn", row=1, col=1)
        fig.update_yaxes(title_text="Emotion", row=1, col=1)
        fig.update_xaxes(title_text="Turn", row=1, col=2)
        fig.update_yaxes(title_text="Intensity", row=1, col=2)
        fig.update_xaxes(title_text="To Category", row=2, col=2)
        fig.update_yaxes(title_text="From Category", row=2, col=2)
        
        return fig
    
    def save_plots(self, analysis_results: List[Dict], shifts: List[Dict] = None,
                  output_dir: str = "plots") -> Dict[str, str]:
        """
        Save all plots to files.
        
        Args:
            analysis_results: List of emotion analysis results
            shifts: List of detected shifts
            output_dir: Output directory for plots
            
        Returns:
            Dictionary mapping plot names to file paths
        """
        import os
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = {}
        
        # Create and save each plot
        plots = {
            'timeline': self.create_emotion_timeline(analysis_results),
            'heatmap': self.create_emotion_heatmap(analysis_results),
            'intensity': self.create_intensity_chart(analysis_results),
            'distribution': self.create_emotion_distribution_pie(analysis_results),
            'transitions': self.create_category_transition_matrix(analysis_results),
            'dashboard': self.create_comprehensive_dashboard(analysis_results, shifts)
        }
        
        if shifts:
            plots['shifts'] = self.create_shift_detection_chart(analysis_results, shifts)
        
        # Save each plot
        for name, fig in plots.items():
            file_path = os.path.join(output_dir, f"{name}.html")
            fig.write_html(file_path)
            saved_files[name] = file_path
        
        return saved_files 