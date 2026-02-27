"""
Example usage of the Text Classification system
"""

from classifier import TextClassifier, create_sample_data
from sklearn.model_selection import train_test_split
import json


def example_1_basic_classification():
    """Example 1: Basic classification with sample data"""
    print("=" * 60)
    print("Example 1: Basic Text Classification")
    print("=" * 60)
    
    # Create and train classifier
    texts, labels = create_sample_data()
    
    classifier = TextClassifier()
    metrics = classifier.train(texts, labels)
    
    print(f"\nTraining Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Classes: {metrics['labels']}")
    print(f"  Samples: {metrics['num_samples']}")
    
    # Make predictions
    test_texts = [
        "Claim rejected due to exclusion",
        "Processing payment for medical expenses",
        "Duplicate submission detected"
    ]
    
    predictions, confidences = classifier.predict(test_texts)
    
    print(f"\nPredictions:")
    for text, pred, conf in zip(test_texts, predictions, confidences):
        print(f"  Text: {text[:50]}...")
        print(f"  → Class: {pred}, Confidence: {conf:.4f}\n")


def example_2_custom_data():
    """Example 2: Training with custom data"""
    print("\n" + "=" * 60)
    print("Example 2: Custom Data Training")
    print("=" * 60)
    
    # Custom insurance claims data
    custom_texts = [
        "Policyholder injured in car accident on highway",
        "Medical imaging tests show no fractures",
        "Prescribed physical therapy for 8 weeks",
        "Pre-authorization form submitted for surgery",
        "Appeal decision upheld - coverage denied",
        "Claim settled with $50,000 payment",
    ]
    
    custom_labels = [
        "accident_report",
        "diagnosis",
        "treatment",
        "authorization",
        "denied",
        "settled"
    ]
    
    # Train
    classifier = TextClassifier()
    metrics = classifier.train(custom_texts, custom_labels)
    print(f"\nTrained on {metrics['num_samples']} samples")
    print(f"Classes: {metrics['labels']}")
    
    # Evaluation
    eval_metrics = classifier.evaluate(custom_texts, custom_labels)
    print(f"Evaluation Accuracy: {eval_metrics['accuracy']:.4f}")


def example_3_batch_predictions():
    """Example 3: Batch predictions with confidence filtering"""
    print("\n" + "=" * 60)
    print("Example 3: Batch Predictions with Confidence Filtering")
    print("=" * 60)
    
    texts, labels = create_sample_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.4, random_state=42
    )
    
    # Train
    classifier = TextClassifier()
    classifier.train(X_train, y_train)
    
    # Batch predictions
    predictions, confidences = classifier.predict(X_test)
    
    print(f"\nBatch Prediction Results ({len(X_test)} samples):")
    print(f"{'Text':<50} {'Prediction':<20} {'Confidence':<12}")
    print("-" * 82)
    
    high_confidence = 0
    for text, pred, conf in zip(X_test, predictions, confidences):
        text_short = text[:50] + "..." if len(text) > 50 else text
        print(f"{text_short:<50} {pred:<20} {conf:.4f}")
        if conf > 0.9:
            high_confidence += 1
    
    print(f"\nHigh Confidence Predictions (>0.9): {high_confidence}/{len(X_test)}")


def example_4_model_persistence():
    """Example 4: Save and load models"""
    print("\n" + "=" * 60)
    print("Example 4: Model Persistence (Save & Load)")
    print("=" * 60)
    
    texts, labels = create_sample_data()
    
    # Create and train
    classifier = TextClassifier()
    classifier.train(texts, labels)
    
    # Save
    model_path = "trained_classifier.pkl"
    classifier.save_model(model_path)
    print(f"✓ Model saved to: {model_path}")
    
    # Load in new instance
    loaded_classifier = TextClassifier(model_path=model_path)
    print(f"✓ Model loaded from: {model_path}")
    
    # Verify predictions are identical
    test_text = ["Claim approved for reimbursement"]
    
    pred1, conf1 = classifier.predict(test_text)
    pred2, conf2 = loaded_classifier.predict(test_text)
    
    print(f"\nOriginal Model: {pred1[0]} ({conf1[0]:.4f})")
    print(f"Loaded Model:   {pred2[0]} ({conf2[0]:.4f})")
    print(f"Predictions Match: {pred1 == pred2}")


def example_5_evaluation_metrics():
    """Example 5: Detailed evaluation metrics"""
    print("\n" + "=" * 60)
    print("Example 5: Detailed Evaluation Metrics")
    print("=" * 60)
    
    texts, labels = create_sample_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42
    )
    
    # Train
    classifier = TextClassifier()
    classifier.train(X_train, y_train)
    
    # Evaluate
    metrics = classifier.evaluate(X_test, y_test)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"\nClassification Report:")
    print(metrics['classification_report'])
    
    print(f"\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    for row in cm:
        print(f"  {row}")


if __name__ == "__main__":
    example_1_basic_classification()
    example_2_custom_data()
    example_3_batch_predictions()
    example_4_model_persistence()
    example_5_evaluation_metrics()
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
