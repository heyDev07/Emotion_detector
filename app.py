"""
Streamlit Web Interface for Emotion Shift Detector
A modern, user-friendly interface for analyzing conversations and detecting emotional shifts
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime
import time

from emotion_detector import EmotionShiftDetector
from utils.visualization import EmotionVisualizer

# Page configuration
st.set_page_config(
    page_title="Emotion Shift Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS styling
st.markdown("""
<style>
    /* Main styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 0;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        text-align: center;
        color: white;
    }
    
    .main-header h1 {
        font-size: 3.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.3rem;
        opacity: 0.9;
        margin: 0;
    }
    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border: none;
        margin: 0.5rem 0;
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0,0,0,0.15);
    }
    
    .metric-card h3 {
        color: #2c3e50;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .metric-card p {
        color: #34495e;
        font-size: 1rem;
        margin: 0;
    }
    
    /* Shift card styling */
    .shift-card {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin: 0.8rem 0;
        border-left: 5px solid #e67e22;
        transition: transform 0.2s ease;
    }
    
    .shift-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0,0,0,0.15);
    }
    
    .shift-card h4 {
        color: #d35400;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    
    .shift-card p {
        color: #2c3e50;
        font-size: 0.95rem;
        margin: 0.3rem 0;
        line-height: 1.4;
    }
    
    .shift-card .methods {
        background: rgba(255,255,255,0.8);
        padding: 0.5rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        font-weight: 500;
    }
    
    .shift-card .score {
        font-weight: 700;
        color: #e67e22;
        font-size: 1.1rem;
    }
    
    /* Success card */
    .success-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #27ae60;
        margin: 0.5rem 0;
    }
    
    /* Error card */
    .error-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #e74c3c;
        margin: 0.5rem 0;
    }
    
    /* Info card */
    .info-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #3498db;
        margin: 0.5rem 0;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: white;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Dataframe styling */
    .dataframe {
        background: white;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    /* Metric styling */
    .metric-container {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
        font-weight: 500;
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Text area styling */
    .stTextArea textarea {
        border-radius: 8px;
        border: 2px solid #e9ecef;
    }
    
    .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        border-radius: 8px;
        border: 2px solid #e9ecef;
    }
    
    .stSelectbox > div > div:focus-within {
        border-color: #667eea;
        box-shadow: 0 0 0 0.2rem rgba(102, 126, 234, 0.25);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_emotion_detector(model_name: str = "SamLowe/roberta-base-go_emotions", confidence_threshold: float = 0.15):
    """Load the emotion detector model (cached for performance)."""
    try:
        with st.spinner(f"Loading emotion detection model: {model_name}"):
            detector = EmotionShiftDetector(model_name)
            # Update confidence threshold
            detector.emotion_analyzer.classifier.confidence_threshold = confidence_threshold
        return detector
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def main():
    """Main application function."""
    
    # Header with modern design
    st.markdown("""
    <div class="main-header">
        <h1>🧠 Emotion Shift Detector</h1>
        <p>Advanced conversation analysis using transformer models</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with improved styling
    with st.sidebar:
        st.markdown("""
        <div style="background: white; padding: 1.5rem; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; margin-bottom: 1.5rem;">⚙️ Settings</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Model selection
        st.subheader("🤖 Model Configuration")
        model_name = st.selectbox(
            "Select Model",
            [
                "SamLowe/roberta-base-go_emotions",
                "j-hartmann/emotion-english-distilroberta-base", 
                "bhadresh-savani/bert-base-uncased-emotion",
                "cardiffnlp/twitter-roberta-base-emotion"
            ],
            help="Choose the pre-trained model for emotion classification"
        )
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.5,
            value=0.15,
            step=0.05,
            help="Lower values detect more emotions, higher values are more selective"
        )
        
        # Analysis options
        st.subheader("🔍 Analysis Options")
        detect_shifts = st.checkbox("Detect Emotional Shifts", value=True)
        normalize_speakers = st.checkbox("Normalize Speaker Names", value=True)
        
        # Visualization options
        st.subheader("📊 Visualization")
        show_heatmap = st.checkbox("Show Emotion Heatmap", value=True)
        show_intensity = st.checkbox("Show Intensity Chart", value=True)
        show_distribution = st.checkbox("Show Emotion Distribution", value=True)
        
        # Export options
        st.subheader("💾 Export Options")
        save_results = st.checkbox("Save Results", value=False)
        if save_results:
            output_dir = st.text_input("Output Directory", "results")
    
    # Load model with selected parameters
    detector = load_emotion_detector(model_name, confidence_threshold)
    if detector is None:
        st.error("Failed to load emotion detection model. Please check your installation.")
        return
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Input", "📊 Analysis", "📈 Visualizations", "📋 Report"])
    
    with tab1:
        st.markdown("""
        <div style="background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; margin-bottom: 1.5rem;">📝 Conversation Input</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Input method selection
        input_method = st.radio(
            "Choose input method:",
            ["Text Input", "File Upload", "Sample Conversations"]
        )
        
        conversation_text = ""
        
        if input_method == "Text Input":
            st.subheader("✍️ Enter Conversation Text")
            conversation_text = st.text_area(
                "Paste your conversation here:",
                height=300,
                placeholder="""Example format:
User: Hello, how are you today?
Agent: I'm doing well, thank you for asking!
User: That's great to hear.
Agent: How can I help you today?
User: I'm feeling frustrated with this issue..."""
            )
            
        elif input_method == "File Upload":
            st.subheader("📁 Upload Conversation File")
            uploaded_file = st.file_uploader(
                "Choose a text file",
                type=['txt', 'csv'],
                help="Upload a text file containing your conversation"
            )
            
            if uploaded_file is not None:
                try:
                    conversation_text = uploaded_file.getvalue().decode("utf-8")
                    st.success(f"Successfully loaded file: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Error reading file: {e}")
        
        elif input_method == "Sample Conversations":
            st.subheader("🎯 Sample Conversations")
            
            sample_option = st.selectbox(
                "Choose a sample conversation:",
                ["Customer Service", "Therapy Session", "Friend Chat", "Work Meeting"]
            )
            
            if sample_option == "Customer Service":
                conversation_text = """Customer: Hi, I'm having trouble with my order
Agent: Hello! I'd be happy to help you with your order. Can you provide your order number?
Customer: Yes, it's #12345. I'm really frustrated because it's been delayed
Agent: I understand your frustration. Let me check the status of your order right away
Customer: Thank you, I appreciate that
Agent: I can see that your order was delayed due to weather conditions
Customer: Oh, that makes sense. I was worried something was wrong
Agent: Everything is fine! Your order should arrive tomorrow
Customer: That's great news! Thank you so much for your help
Agent: You're very welcome! Is there anything else I can assist you with?
Customer: No, that's all I needed. You've been very helpful
Agent: I'm glad I could help! Have a wonderful day
Customer: You too! Thanks again"""
            
            elif sample_option == "Therapy Session":
                conversation_text = """Therapist: How have you been feeling this week?
Patient: I've been feeling really anxious and overwhelmed
Therapist: I can hear that this has been difficult for you. Can you tell me more?
Patient: Work has been so stressful, and I'm not sleeping well
Therapist: That sounds very challenging. How is that affecting your daily life?
Patient: I'm irritable with my family, and I feel guilty about it
Therapist: That's a common response to stress. Let's explore some coping strategies
Patient: I'd really like that. I want to feel better
Therapist: That's a great attitude. We can work on this together
Patient: Thank you, that gives me hope"""
            
            elif sample_option == "Friend Chat":
                conversation_text = """Alice: Hey! How was your weekend?
Bob: It was amazing! I went hiking and the weather was perfect
Alice: That sounds wonderful! Where did you go?
Bob: Mount Tamalpais. The views were incredible
Alice: I'm so jealous! I spent the weekend studying
Bob: Oh no, that sounds boring. You should come next time!
Alice: I'd love to! When are you planning to go again?
Bob: Maybe next weekend? The forecast looks good
Alice: That would be perfect! I need a break from studying
Bob: Great! It's a date then"""
            
            elif sample_option == "Work Meeting":
                conversation_text = """Manager: Let's start the weekly team meeting
Employee1: Good morning everyone
Employee2: Hi team, excited to share our progress
Manager: Great! Let's hear about the project updates
Employee1: We've completed 80% of the deliverables
Manager: Excellent work! That's ahead of schedule
Employee2: We did encounter some challenges with the API integration
Manager: What kind of challenges are we talking about?
Employee1: The third-party service was down for maintenance
Manager: How did you handle that situation?
Employee2: We implemented a fallback solution and documented the issue
Manager: That's exactly the kind of proactive thinking I like to see"""
        
        if conversation_text:
            st.subheader("👀 Preview")
            st.text_area("Conversation Preview:", conversation_text, height=200, disabled=True)
    
    with tab2:
        st.markdown("""
        <div style="background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; margin-bottom: 1.5rem;">📊 Analysis Results</h2>
        </div>
        """, unsafe_allow_html=True)
        
        if conversation_text:
            # Analyze button
            if st.button("🚀 Analyze Conversation", type="primary"):
                with st.spinner("Analyzing conversation..."):
                    try:
                        # Perform analysis
                        results = detector.analyze_conversation(
                            conversation_text,
                            detect_shifts=detect_shifts,
                            normalize_speakers=normalize_speakers
                        )
                        
                        # Store results in session state
                        st.session_state.analysis_results = results
                        st.session_state.conversation_text = conversation_text
                        
                        st.success("Analysis completed successfully!")
                        
                    except Exception as e:
                        st.error(f"Error during analysis: {e}")
                        return
            
            # Display results if available
            if hasattr(st.session_state, 'analysis_results'):
                results = st.session_state.analysis_results
                
                # Summary metrics with modern cards
                st.subheader("📈 Summary Metrics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{results['conversation_info']['total_turns']}</div>
                        <div class="metric-label">Total Turns</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{results['summary']['unique_emotions']}</div>
                        <div class="metric-label">Unique Emotions</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{results['summary']['total_shifts']}</div>
                        <div class="metric-label">Emotional Shifts</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div class="metric-container">
                        <div class="metric-value">{results['summary']['avg_confidence']:.3f}</div>
                        <div class="metric-label">Avg Confidence</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Conversation info
                st.subheader("ℹ️ Conversation Information")
                info_col1, info_col2 = st.columns(2)
                
                with info_col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>📋 Format & Model</h3>
                        <p><strong>Format Detected:</strong> {results['conversation_info']['format_detected']}</p>
                        <p><strong>Model Used:</strong> {results['conversation_info']['model_used']}</p>
                        <p><strong>Most Common Emotion:</strong> {results['summary']['most_common_emotion']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with info_col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3>📊 Statistics</h3>
                        <p><strong>Average Intensity:</strong> {results['summary']['avg_intensity']:.3f}</p>
                        <p><strong>Unique Speakers:</strong> {results['summary']['unique_speakers']}</p>
                        <p><strong>Analysis Status:</strong> {results['summary']['status']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Emotion analysis table
                st.subheader("🎭 Emotion Analysis")
                if results['emotion_analysis']:
                    emotion_df = pd.DataFrame([
                        {
                            'Turn': i + 1,
                            'Speaker': result.get('speaker', 'Unknown'),
                            'Message': result.get('original_message', '')[:50] + '...' if len(result.get('original_message', '')) > 50 else result.get('original_message', ''),
                            'Primary Emotion': result['primary_emotion'],
                            'Confidence': f"{result['confidence']:.3f}",
                            'Intensity': f"{result['intensity']:.3f}",
                            'Category': result['category']
                        }
                        for i, result in enumerate(results['emotion_analysis'])
                    ])
                    
                    st.dataframe(emotion_df, use_container_width=True)
                
                # Emotional shifts with improved styling
                if results['shifts']:
                    st.subheader("🔄 Emotional Shifts Detected")
                    
                    for i, shift in enumerate(results['shifts'][:5]):  # Show top 5 shifts
                        methods = ', '.join(shift.get('methods', []))
                        score = shift.get('combined_score', 0)
                        
                        # Get emotion transition info
                        from_emotion = "Unknown"
                        to_emotion = "Unknown"
                        
                        if 'details' in shift and 'primary_emotion_change' in shift['details']:
                            from_emotion = shift['details']['primary_emotion_change'].get('from_emotion', 'Unknown')
                            to_emotion = shift['details']['primary_emotion_change'].get('to_emotion', 'Unknown')
                        
                        st.markdown(f"""
                        <div class="shift-card">
                            <h4>Shift {i+1} (Turn {shift['index']})</h4>
                            <div class="methods">Methods: {methods}</div>
                            <p class="score">Score: {score:.3f}</p>
                            <p><strong>Transition:</strong> {from_emotion} → {to_emotion}</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Speaker analysis
                if results['speaker_statistics']:
                    st.subheader("👥 Speaker Analysis")
                    speaker_stats = results['speaker_statistics']
                    
                    if 'speaker_statistics' in speaker_stats:
                        speaker_df = pd.DataFrame([
                            {
                                'Speaker': speaker,
                                'Turns': stats['turn_count'],
                                'Percentage': f"{stats['percentage']:.1%}",
                                'Avg Message Length': f"{stats['avg_message_length']:.1f}",
                                'Total Characters': stats['total_characters']
                            }
                            for speaker, stats in speaker_stats['speaker_statistics'].items()
                        ])
                        
                        st.dataframe(speaker_df, use_container_width=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h3>💡 Get Started</h3>
                <p>Please enter conversation text in the Input tab to start analysis.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("""
        <div style="background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; margin-bottom: 1.5rem;">📈 Visualizations</h2>
        </div>
        """, unsafe_allow_html=True)
        
        if hasattr(st.session_state, 'analysis_results'):
            results = st.session_state.analysis_results
            emotion_results = results.get('emotion_analysis', [])
            shifts = results.get('shifts', [])
            
            if emotion_results:
                # Create visualizer
                visualizer = EmotionVisualizer()
                
                # Dashboard
                st.subheader("📊 Comprehensive Dashboard")
                dashboard_fig = visualizer.create_comprehensive_dashboard(emotion_results, shifts)
                st.plotly_chart(dashboard_fig, use_container_width=True)
                
                # Individual charts
                col1, col2 = st.columns(2)
                
                with col1:
                    if show_heatmap:
                        st.subheader("🔥 Emotion Heatmap")
                        heatmap_fig = visualizer.create_emotion_heatmap(emotion_results)
                        st.plotly_chart(heatmap_fig, use_container_width=True)
                    
                    if show_intensity:
                        st.subheader("📈 Emotional Intensity")
                        intensity_fig = visualizer.create_intensity_chart(emotion_results)
                        st.plotly_chart(intensity_fig, use_container_width=True)
                
                with col2:
                    if show_distribution:
                        st.subheader("🥧 Emotion Distribution")
                        distribution_fig = visualizer.create_emotion_distribution_pie(emotion_results)
                        st.plotly_chart(distribution_fig, use_container_width=True)
                    
                    if shifts:
                        st.subheader("🔄 Shift Detection")
                        shift_fig = visualizer.create_shift_detection_chart(emotion_results, shifts)
                        st.plotly_chart(shift_fig, use_container_width=True)
                
                # Timeline
                st.subheader("⏰ Emotion Timeline")
                timeline_fig = visualizer.create_emotion_timeline(emotion_results)
                st.plotly_chart(timeline_fig, use_container_width=True)
                
                # Category transitions
                st.subheader("🔄 Category Transitions")
                transition_fig = visualizer.create_category_transition_matrix(emotion_results)
                st.plotly_chart(transition_fig, use_container_width=True)
            else:
                st.markdown("""
                <div class="info-card">
                    <h3>⚠️ No Data Available</h3>
                    <p>No emotion analysis results available for visualization.</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-card">
                <h3>💡 Get Started</h3>
                <p>Please run analysis in the Analysis tab to see visualizations.</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("""
        <div style="background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h2 style="color: #2c3e50; margin-bottom: 1.5rem;">📋 Detailed Report</h2>
        </div>
        """, unsafe_allow_html=True)
        
        if hasattr(st.session_state, 'analysis_results'):
            results = st.session_state.analysis_results
            
            # Generate report
            report_text = detector.generate_report(results)
            
            # Display report
            st.subheader("📄 Analysis Report")
            st.text_area("Report", report_text, height=600, disabled=True)
            
            # Download options
            st.subheader("💾 Download Options")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Download report
                st.download_button(
                    label="📄 Download Report (TXT)",
                    data=report_text,
                    file_name=f"emotion_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
            
            with col2:
                # Download JSON results
                json_data = json.dumps(results, indent=2, default=str)
                st.download_button(
                    label="📊 Download Results (JSON)",
                    data=json_data,
                    file_name=f"emotion_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            with col3:
                # Save all results
                if st.button("💾 Save All Results"):
                    if save_results:
                        try:
                            saved_files = detector.save_results(results, output_dir)
                            st.success(f"Results saved to {output_dir}/")
                            for file_type, file_path in saved_files.items():
                                st.info(f"{file_type}: {file_path}")
                        except Exception as e:
                            st.error(f"Error saving results: {e}")
                    else:
                        st.warning("Please enable 'Save Results' in the sidebar settings.")
        else:
            st.markdown("""
            <div class="info-card">
                <h3>💡 Get Started</h3>
                <p>Please run analysis in the Analysis tab to generate a report.</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main() 