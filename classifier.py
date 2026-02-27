"""
Multi-Class Text Classification System
Implements both traditional ML (scikit-learn) and Deep Learning (BERT) approaches
for claims issue type classification.

Author: Vijaya Kumar Sala
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import joblib
import json
from pathlib import Path
from typing import List, Dict, Tuple


class TextClassifier:
    """Traditional ML-based text classifier using Multinomial Naive Bayes"""
    
    def __init__(self, model_path: str = None):
        """
        Initialize classifier
        
        Args:
            model_path: Path to pretrained model (if exists)
        """
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.model_path = model_path
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def train(self, texts: List[str], labels: List[str]) -> Dict:
        """
        Train Multinomial Naive Bayes classifier
        
        Args:
            texts: List of input texts
            labels: List of corresponding labels
            
        Returns:
            Dictionary with training metrics
        """
        # Create pipeline
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, ngram_range=(1, 2))),
            ('mnb', MultinomialNB())
        ])
        
        # Encode labels
        unique_labels = list(set(labels))
        self.label_encoder = {label: idx for idx, label in enumerate(unique_labels)}
        encoded_labels = [self.label_encoder[label] for label in labels]
        
        # Train model
        self.model.fit(texts, encoded_labels)
        
        # Evaluate on training data
        predictions = self.model.predict(texts)
        accuracy = accuracy_score(encoded_labels, predictions)
        
        return {
            'accuracy': float(accuracy),
            'num_classes': len(unique_labels),
            'num_samples': len(texts),
            'labels': unique_labels
        }
    
    def predict(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Predict labels for texts
        
        Args:
            texts: List of texts to classify
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get predictions and probabilities
        predictions = self.model.predict(texts)
        probabilities = self.model.predict_proba(texts)
        confidences = np.max(probabilities, axis=1)
        
        # Decode labels
        reverse_encoder = {v: k for k, v in self.label_encoder.items()}
        predicted_labels = [reverse_encoder[pred] for pred in predictions]
        
        return predicted_labels, confidences.tolist()
    
    def evaluate(self, texts: List[str], labels: List[str]) -> Dict:
        """
        Evaluate model performance
        
        Args:
            texts: Test texts
            labels: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        predictions, _ = self.predict(texts)
        
        # Calculate metrics
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': float(accuracy),
            'classification_report': classification_report(labels, predictions),
            'confusion_matrix': confusion_matrix(labels, predictions).tolist()
        }
    
    def save_model(self, path: str):
        """Save trained model"""
        joblib.dump({
            'model': self.model,
            'label_encoder': self.label_encoder
        }, path)
    
    def load_model(self, path: str):
        """Load trained model"""
        data = joblib.load(path)
        self.model = data['model']
        self.label_encoder = data['label_encoder']


class BERTClassifier:
    """Deep Learning-based classifier using fine-tuned BERT"""
    
    def __init__(self, model_name: str = "bert-base-uncased"):
        """
        Initialize BERT classifier
        
        Args:
            model_name: Pretrained BERT model name
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        self.label_encoder = None
    
    def prepare_for_inference(self, labels: List[str]):
        """
        Prepare model configuration for inference
        
        Args:
            labels: Unique class labels
        """
        self.label_encoder = {label: idx for idx, label in enumerate(labels)}
        reverse_encoder = {v: k for k, v in self.label_encoder.items()}
        
        # Load pretrained model for classification
        num_labels = len(labels)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=num_labels
        )
        
        # Store reverse mapping
        self.reverse_encoder = reverse_encoder
        
        return self
    
    def predict(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        Predict using BERT (requires model to be loaded)
        
        Args:
            texts: Texts to classify
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not prepared. Call prepare_for_inference() first.")
        
        # Create pipeline
        classifier = pipeline(
            "zero-shot-classification",
            model=self.model_name,
            tokenizer=self.tokenizer
        )
        
        predictions = []
        confidences = []
        
        for text in texts:
            # Get predictions
            result = classifier(text[:512], list(self.reverse_encoder.values()))
            predictions.append(result['labels'][0])
            confidences.append(result['scores'][0])
        
        return predictions, confidences


# Example usage and utilities
def create_sample_data() -> Tuple[List[str], List[str]]:
    """Create sample claims classification data"""
    
    texts = [
        "The claim was rejected due to pre-existing condition not listed in policy",
        "Payment processed successfully for hospitalization expenses",
        "Duplicate claim submitted for same incident on 01/15/2024",
        "Claim denied - procedure not covered under current plan",
        "Reimbursement pending verification of medical records",
        "Appeal filed against claim rejection decision",
        "Authorization required before procedure can be approved",
        "Claim amount exceeds policy coverage limit",
        "Medical documentation incomplete please provide updated records",
        "Claim approved pending final documentation review",
    ]
    
    labels = [
        "rejection_reason",
        "approved",
        "duplicate",
        "denied",
        "pending",
        "appeal",
        "authorization_needed",
        "coverage_limit",
        "documentation_issue",
        "approved"
    ]
    
    return texts, labels


if __name__ == "__main__":
    # Create sample data
    texts, labels = create_sample_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42
    )
    
    # Train classifier
    classifier = TextClassifier()
    train_metrics = classifier.train(X_train, y_train)
    print("Training Metrics:", train_metrics)
    
    # Evaluate
    eval_metrics = classifier.evaluate(X_test, y_test)
    print("\nEvaluation Metrics:")
    print(f"Accuracy: {eval_metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(eval_metrics['classification_report'])
    
    # Make predictions
    test_texts = [
        "Claim rejected due to coverage exclusion",
        "Payment successfully processed"
    ]
    predictions, confidences = classifier.predict(test_texts)
    
    print("\nPredictions:")
    for text, pred, conf in zip(test_texts, predictions, confidences):
        print(f"Text: {text}")
        print(f"Prediction: {pred} (confidence: {conf:.4f})\n")
    
    # Save model
    classifier.save_model("text_classifier_mnb.pkl")
    print("Model saved to text_classifier_mnb.pkl")
