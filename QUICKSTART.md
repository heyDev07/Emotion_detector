# 🚀 Quick Start Guide

Get up and running with the Emotion Shift Detector in minutes!

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## 🔧 Installation

### Option 1: Install from requirements.txt
```bash
# Clone or download the project
cd emotion-shift-detector

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Option 2: Install using setup.py
```bash
pip install -e .
```

## 🎯 Quick Start

### 1. Using the Web Interface (Recommended)

```bash
# Start the Streamlit app
streamlit run app.py
```

Then open your browser to `http://localhost:8501` and:
1. Go to the "Input" tab
2. Choose "Sample Conversations" or paste your own conversation
3. Click "Analyze Conversation"
4. View results in the "Analysis", "Visualizations", and "Report" tabs

### 2. Using Python API

```python
from emotion_detector import EmotionShiftDetector

# Initialize the detector
detector = EmotionShiftDetector()

# Analyze a conversation
conversation = """
User: Hi, I'm feeling frustrated with this issue
Agent: I understand your frustration, let me help you
User: Thank you, that means a lot
"""

results = detector.analyze_conversation(conversation)

# View results
print(f"Total turns: {results['conversation_info']['total_turns']}")
print(f"Emotional shifts: {results['summary']['total_shifts']}")
print(f"Most common emotion: {results['summary']['most_common_emotion']}")
```

### 3. Running the Example

```bash
# Run the example script
python example.py
```

### 4. Running Tests

```bash
# Run comprehensive tests
python test_emotion_detector.py
```

## 📝 Input Formats

The system accepts conversations in various formats:

### Simple Format
```
User: Hello, how are you?
Agent: I'm doing well, thank you!
User: That's great to hear.
```

### With Timestamps
```
[2024-01-15 10:30:15] User: I'm feeling frustrated
[2024-01-15 10:30:45] Agent: I understand your frustration
[2024-01-15 10:31:00] User: Thank you for understanding
```

### File Upload
- Upload `.txt` or `.csv` files through the web interface
- Or use the Python API: `detector.analyze_conversation_file("path/to/file.txt")`

## 🎨 Features

### Emotion Classification
- **28 emotions** including joy, sadness, anger, fear, surprise, and more
- **Confidence scores** for each emotion prediction
- **Emotional intensity** measurement

### Shift Detection
- **Multiple algorithms** for detecting emotional shifts
- **Combined scoring** for accurate shift detection
- **Shift magnitude** and **confidence** metrics

### Visualization
- **Interactive timelines** showing emotion progression
- **Heatmaps** of emotion probabilities
- **Intensity charts** and **distribution plots**
- **Comprehensive dashboard** with multiple views

### Speaker Analysis
- **Automatic speaker detection** and normalization
- **Speaker statistics** and patterns
- **Conversation flow** analysis

## 📊 Output

The system provides:

1. **Emotion Analysis**: Primary emotion, confidence, intensity for each turn
2. **Shift Detection**: Points where emotions change significantly
3. **Speaker Analysis**: Speaker identification and statistics
4. **Visualizations**: Interactive charts and plots
5. **Reports**: Detailed text reports with insights

## 🔧 Configuration

### Model Selection
```python
# Use different pre-trained models
detector = EmotionShiftDetector("SamLowe/roberta-base-go_emotions")  # Default
detector = EmotionShiftDetector("j-hartmann/emotion-english-distilroberta-base")
```

### Analysis Options
```python
# Customize analysis parameters
results = detector.analyze_conversation(
    conversation_text,
    detect_shifts=True,      # Enable/disable shift detection
    normalize_speakers=True  # Normalize speaker names
)
```

## 🚨 Troubleshooting

### Common Issues

1. **Model Loading Error**
   ```bash
   # Ensure you have internet connection for model download
   # Check if transformers library is installed
   pip install transformers
   ```

2. **NLTK Data Missing**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

3. **Memory Issues**
   - Use smaller conversations for testing
   - Close other applications to free up memory
   - Consider using CPU instead of GPU if available

### Getting Help

- Check the full documentation in `README.md`
- Run the test script: `python test_emotion_detector.py`
- Use the example script: `python example.py`

## 🎉 Next Steps

1. **Explore the web interface** - Try different sample conversations
2. **Upload your own conversations** - Test with real data
3. **Customize the analysis** - Adjust parameters in the sidebar
4. **Export results** - Save reports and visualizations
5. **Integrate into your workflow** - Use the Python API in your projects

Happy analyzing! 🧠✨ 