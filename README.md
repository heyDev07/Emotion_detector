# 🚀 Emotion-Shift Detector in Conversations using Transformers

A powerful tool that analyzes conversations and detects emotional shifts between turns using transformer models. Perfect for mental health monitoring, chatbot empathy improvement, customer service QA, and social media sentiment tracking.

## 🧠 Features

- **Emotion Classification**: Uses pre-trained transformer models (BERT, DistilBERT, RoBERTa) for accurate emotion detection
- **Shift Detection**: Identifies significant emotional changes between conversation turns
- **Speaker Diarization**: Automatically detects different speakers in conversations
- **Visualization**: Interactive timeline and heatmap of emotional progression
- **Web Interface**: User-friendly Streamlit interface for easy interaction
- **Batch Processing**: Handle multiple conversations efficiently

## 🔧 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd emotion-shift-detector
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download required NLTK data:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## 🚀 Quick Start

### Using the Web Interface
```bash
streamlit run app.py
```

### Using the Python API
```python
from emotion_detector import EmotionShiftDetector

detector = EmotionShiftDetector()
results = detector.analyze_conversation("path/to/conversation.txt")
detector.visualize_results(results)
```

## 📁 Project Structure

```
emotion-shift-detector/
├── app.py                          # Streamlit web interface
├── emotion_detector.py             # Main emotion detection logic
├── models/
│   ├── emotion_classifier.py       # Transformer-based emotion classifier
│   └── shift_detector.py           # Emotional shift detection algorithms
├── utils/
│   ├── text_processor.py           # Text preprocessing utilities
│   ├── speaker_diarization.py      # Speaker identification
│   └── visualization.py            # Plotting and visualization functions
├── data/
│   ├── sample_conversations/       # Example conversation files
│   └── models/                     # Downloaded model files
├── tests/                          # Unit tests
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 📊 Supported Emotion Categories

The model can detect 28 different emotions:
- admiration, amusement, anger, annoyance, approval, caring, confusion
- curiosity, desire, disappointment, disapproval, disgust, embarrassment
- excitement, fear, gratitude, grief, joy, love, nervousness
- optimism, pride, realization, relief, remorse, sadness, surprise, neutral

## 🎯 Use Cases

- **Mental Health Monitoring**: Track emotional patterns in therapy sessions
- **Chatbot Empathy**: Improve AI responses based on user emotional state
- **Customer Service QA**: Analyze customer satisfaction and emotional journey
- **Social Media Analysis**: Monitor sentiment trends in online conversations
- **Research**: Study emotional dynamics in group discussions

## 🔍 Input Format

The system accepts conversations in various formats:

### Simple Text Format
```
User: Hello, how are you today?
Agent: I'm doing well, thank you for asking!
User: That's great to hear.
```

### Timestamped Format
```
[2024-01-15 10:30:15] User: I'm feeling frustrated with this issue
[2024-01-15 10:30:45] Agent: I understand your frustration, let me help you
[2024-01-15 10:31:00] User: Thank you, that means a lot
```

## 📈 Output

The system provides:
1. **Emotion Labels**: Each utterance classified with primary and secondary emotions
2. **Confidence Scores**: Probability scores for each emotion
3. **Shift Detection**: Points where emotions change significantly
4. **Visualizations**: Interactive charts showing emotional progression
5. **Summary Report**: Key insights and statistics

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Hugging Face for transformer models
- Google Research for the Go Emotions dataset
- Streamlit for the web interface framework 