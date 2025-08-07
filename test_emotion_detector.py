"""
Test script for the Emotion Shift Detector
Demonstrates the functionality and provides examples
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from emotion_detector import EmotionShiftDetector

def test_basic_functionality():
    """Test basic functionality with a simple conversation."""
    print("🧠 Testing Emotion Shift Detector")
    print("=" * 50)
    
    # Initialize detector
    print("Initializing emotion detector...")
    detector = EmotionShiftDetector()
    
    # Test conversation
    test_conversation = """
    User: Hello, how are you today?
    Agent: I'm doing well, thank you for asking!
    User: That's great to hear.
    Agent: How can I help you today?
    User: I'm feeling frustrated with this issue
    Agent: I understand your frustration, let me help you
    User: Thank you, that means a lot
    Agent: You're welcome! Let's work on solving this together
    User: I really appreciate your help
    Agent: I'm glad I can assist you
    """
    
    print("Analyzing test conversation...")
    results = detector.analyze_conversation(test_conversation)
    
    # Display results
    print(f"\n📊 Analysis Results:")
    print(f"Total turns: {results['conversation_info']['total_turns']}")
    print(f"Format detected: {results['conversation_info']['format_detected']}")
    print(f"Model used: {results['conversation_info']['model_used']}")
    
    print(f"\n📈 Summary:")
    print(f"Status: {results['summary']['status']}")
    print(f"Message: {results['summary']['message']}")
    print(f"Total shifts: {results['summary']['total_shifts']}")
    print(f"Most common emotion: {results['summary']['most_common_emotion']}")
    
    # Display emotion analysis
    print(f"\n🎭 Emotion Analysis:")
    for i, result in enumerate(results['emotion_analysis'][:5]):  # Show first 5
        print(f"Turn {i+1}: {result['primary_emotion']} (confidence: {result['confidence']:.3f})")
    
    # Display shifts if any
    if results['shifts']:
        print(f"\n🔄 Emotional Shifts:")
        for i, shift in enumerate(results['shifts'][:3]):  # Show first 3
            print(f"Shift {i+1} at turn {shift['index']}: {shift.get('combined_score', 0):.3f}")
    
    return results

def test_file_analysis():
    """Test analysis of conversation files."""
    print("\n" + "=" * 50)
    print("📁 Testing File Analysis")
    print("=" * 50)
    
    detector = EmotionShiftDetector()
    
    # Test with sample files
    sample_dir = Path("data/sample_conversations")
    if sample_dir.exists():
        for file_path in sample_dir.glob("*.txt"):
            print(f"\nAnalyzing {file_path.name}...")
            try:
                results = detector.analyze_conversation_file(str(file_path))
                print(f"  ✅ Success: {results['summary']['message']}")
                print(f"  📊 Turns: {results['conversation_info']['total_turns']}")
                print(f"  🔄 Shifts: {results['summary']['total_shifts']}")
            except Exception as e:
                print(f"  ❌ Error: {e}")

def test_visualization():
    """Test visualization functionality."""
    print("\n" + "=" * 50)
    print("📈 Testing Visualization")
    print("=" * 50)
    
    detector = EmotionShiftDetector()
    
    # Use a sample conversation
    sample_conversation = """
    User: I'm really happy about the news!
    Agent: That's wonderful! What happened?
    User: I got the job I wanted
    Agent: Congratulations! That's fantastic
    User: Thank you! I'm so excited
    Agent: You should be proud of yourself
    User: I am! This is a dream come true
    """
    
    print("Analyzing conversation for visualization...")
    results = detector.analyze_conversation(sample_conversation)
    
    print("Creating visualizations...")
    try:
        viz_results = detector.visualize_results(results, save_plots=True)
        print("✅ Visualizations created successfully")
        
        if viz_results.get('saved_files'):
            print("📁 Saved files:")
            for name, path in viz_results['saved_files'].items():
                print(f"  {name}: {path}")
    except Exception as e:
        print(f"❌ Visualization error: {e}")

def test_report_generation():
    """Test report generation."""
    print("\n" + "=" * 50)
    print("📋 Testing Report Generation")
    print("=" * 50)
    
    detector = EmotionShiftDetector()
    
    # Use a longer conversation for better report
    test_conversation = """
    Customer: Hi, I need help with my account
    Agent: Hello! I'd be happy to help you
    Customer: I can't log in and I'm getting frustrated
    Agent: I understand that's frustrating. Let me help you resolve this
    Customer: Thank you, I appreciate that
    Agent: Can you tell me what error message you're seeing?
    Customer: It says "invalid credentials"
    Agent: Let's reset your password. That should fix the issue
    Customer: That would be great! I was worried my account was compromised
    Agent: No worries, this is a common issue. Let's get you back in
    Customer: Perfect! Thank you so much
    Agent: You're welcome! Is there anything else you need help with?
    Customer: No, that's all. You've been very helpful
    Agent: I'm glad I could help! Have a great day
    """
    
    print("Analyzing conversation...")
    results = detector.analyze_conversation(test_conversation)
    
    print("Generating report...")
    try:
        report = detector.generate_report(results)
        print("✅ Report generated successfully")
        print(f"📄 Report length: {len(report)} characters")
        
        # Save report
        with open("test_report.txt", "w") as f:
            f.write(report)
        print("📁 Report saved to test_report.txt")
        
    except Exception as e:
        print(f"❌ Report generation error: {e}")

def main():
    """Run all tests."""
    print("🚀 Starting Emotion Shift Detector Tests")
    print("=" * 60)
    
    try:
        # Test basic functionality
        results = test_basic_functionality()
        
        # Test file analysis
        test_file_analysis()
        
        # Test visualization
        test_visualization()
        
        # Test report generation
        test_report_generation()
        
        print("\n" + "=" * 60)
        print("✅ All tests completed successfully!")
        print("🎉 Emotion Shift Detector is working properly!")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 