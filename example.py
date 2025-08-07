"""
Simple example demonstrating the Emotion Shift Detector
"""

from emotion_detector import EmotionShiftDetector

def main():
    """Demonstrate the emotion shift detector with a simple example."""
    
    print("🧠 Emotion Shift Detector Example")
    print("=" * 40)
    
    # Initialize the detector
    detector = EmotionShiftDetector()
    
    # Example conversation with emotional shifts
    conversation = """
    User: Hi there! I'm feeling great today
    Agent: Hello! That's wonderful to hear
    User: I just got some amazing news
    Agent: Oh, what happened?
    User: I got promoted at work!
    Agent: Congratulations! That's fantastic news
    User: Thank you! I'm so excited about it
    Agent: You should be proud of yourself
    User: I am! But I'm also a bit nervous
    Agent: That's completely normal for a new role
    User: You're right, I'm just overthinking it
    Agent: It's natural to feel that way
    User: Thanks for the reassurance
    Agent: You're welcome! You'll do great
    User: I really appreciate your support
    """
    
    print("Analyzing conversation...")
    
    # Analyze the conversation
    results = detector.analyze_conversation(conversation)
    
    # Display results
    print(f"\n📊 Results:")
    print(f"Total turns: {results['conversation_info']['total_turns']}")
    print(f"Emotional shifts detected: {results['summary']['total_shifts']}")
    print(f"Most common emotion: {results['summary']['most_common_emotion']}")
    
    print(f"\n🎭 Emotion Analysis:")
    for i, result in enumerate(results['emotion_analysis']):
        speaker = result.get('speaker', 'Unknown')
        emotion = result['primary_emotion']
        confidence = result['confidence']
        print(f"Turn {i+1} ({speaker}): {emotion} ({confidence:.3f})")
    
    if results['shifts']:
        print(f"\n🔄 Emotional Shifts:")
        for i, shift in enumerate(results['shifts']):
            print(f"Shift {i+1} at turn {shift['index']}: {shift.get('combined_score', 0):.3f}")
    
    # Generate a simple report
    print(f"\n📋 Report:")
    report = detector.generate_report(results)
    print(report[:500] + "..." if len(report) > 500 else report)
    
    print("\n✅ Example completed!")

if __name__ == "__main__":
    main() 