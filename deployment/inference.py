#!/usr/bin/env python3
"""
Inference Script for PIPI Detection Model

This script demonstrates how to make predictions using the deployed model
in both real-time and batch modes.

Author: Juan (BP Interview Demo)
"""

import numpy as np
import pandas as pd
from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer
import json


# Feature configuration (must match training!)
FEATURES = [
    'pressure_diff_rolling_mean',
    'pressure_slope', 
    'flow_rate_rolling_mean',
    'sand_concentration_rolling_mean',
    'valve_position_change',
    'duration_seconds',
    'pressure_variance'
]


def create_sample_data(n_samples=5):
    """
    Create sample PIPI-like data for testing
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with sample features
    """
    np.random.seed(42)
    
    # Simulate different scenarios
    samples = []
    
    # Normal operation
    samples.append({
        'pressure_diff_rolling_mean': 85.0,
        'pressure_slope': 0.5,
        'flow_rate_rolling_mean': 50.0,
        'sand_concentration_rolling_mean': 15.0,
        'valve_position_change': 0.1,
        'duration_seconds': 120.0,
        'pressure_variance': 5.0
    })
    
    # Likely PIPI event (high pressure diff, steep slope, long duration)
    samples.append({
        'pressure_diff_rolling_mean': 250.0,
        'pressure_slope': 4.5,
        'flow_rate_rolling_mean': 45.0,
        'sand_concentration_rolling_mean': 18.0,
        'valve_position_change': 0.8,
        'duration_seconds': 450.0,
        'pressure_variance': 25.0
    })
    
    # Borderline case
    samples.append({
        'pressure_diff_rolling_mean': 150.0,
        'pressure_slope': 2.0,
        'flow_rate_rolling_mean': 48.0,
        'sand_concentration_rolling_mean': 16.0,
        'valve_position_change': 0.4,
        'duration_seconds': 280.0,
        'pressure_variance': 12.0
    })
    
    # Add random samples if more needed
    while len(samples) < n_samples:
        samples.append({
            'pressure_diff_rolling_mean': np.random.uniform(80, 300),
            'pressure_slope': np.random.uniform(0, 5),
            'flow_rate_rolling_mean': np.random.uniform(40, 55),
            'sand_concentration_rolling_mean': np.random.uniform(10, 20),
            'valve_position_change': np.random.uniform(0, 1),
            'duration_seconds': np.random.uniform(100, 500),
            'pressure_variance': np.random.uniform(3, 30)
        })
    
    df = pd.DataFrame(samples)
    return df[FEATURES]


def predict_realtime(endpoint_name, input_data):
    """
    Make real-time predictions using deployed endpoint
    
    Args:
        endpoint_name: Name of the SageMaker endpoint
        input_data: DataFrame or numpy array with features
        
    Returns:
        predictions: Array of predictions (0=normal, 1=PIPI)
    """
    print("="*80)
    print("REAL-TIME PREDICTION")
    print("="*80)
    
    # Create predictor
    predictor = Predictor(
        endpoint_name=endpoint_name,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer()
    )
    
    # Convert to numpy if DataFrame
    if isinstance(input_data, pd.DataFrame):
        print(f"\n📊 Input: {len(input_data)} samples × {len(input_data.columns)} features")
        input_array = input_data.values
    else:
        input_array = input_data
        print(f"\n📊 Input: {input_array.shape}")
    
    # Make prediction
    print(f"\n🔮 Calling endpoint: {endpoint_name}")
    predictions = predictor.predict(input_array)
    
    # Display results
    print(f"\n{'='*80}")
    print("PREDICTIONS")
    print(f"{'='*80}")
    
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    
    for i, pred in enumerate(predictions):
        status = "🚨 PIPI EVENT" if pred == 1 else "✅ NORMAL"
        print(f"Sample {i+1}: {status} (prediction={pred})")
    
    pipi_count = np.sum(predictions == 1)
    print(f"\n📊 Summary: {pipi_count}/{len(predictions)} PIPI events detected")
    
    return predictions


def predict_with_confidence(endpoint_name, input_data):
    """
    Make predictions with probability estimates
    
    Note: This requires the model to output probabilities
    For RandomForest, this needs predict_proba instead of predict
    
    Args:
        endpoint_name: Name of endpoint
        input_data: Input features
        
    Returns:
        predictions and probabilities
    """
    predictor = Predictor(
        endpoint_name=endpoint_name,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer()
    )
    
    if isinstance(input_data, pd.DataFrame):
        input_array = input_data.values
    else:
        input_array = input_data
    
    # Get predictions
    predictions = predictor.predict(input_array)
    
    # For probability predictions, you'd modify the inference.py script
    # to return both class and probability
    
    return predictions


def explain_prediction(sample_features, prediction):
    """
    Provide human-readable explanation of prediction
    
    Args:
        sample_features: Dictionary or Series of feature values
        prediction: Model prediction (0 or 1)
    """
    if isinstance(sample_features, pd.Series):
        features = sample_features.to_dict()
    else:
        features = sample_features
    
    print(f"\n{'='*80}")
    print("PREDICTION EXPLANATION")
    print(f"{'='*80}")
    print(f"Prediction: {'PIPI EVENT 🚨' if prediction == 1 else 'NORMAL ✅'}")
    print(f"\nKey Indicators:")
    
    # Analyze key features
    pressure_diff = features.get('pressure_diff_rolling_mean', 0)
    slope = features.get('pressure_slope', 0)
    duration = features.get('duration_seconds', 0)
    
    if pressure_diff > 200:
        print(f"  ⚠️  High pressure differential: {pressure_diff:.1f} psi")
    else:
        print(f"  ✅ Normal pressure differential: {pressure_diff:.1f} psi")
    
    if slope > 3:
        print(f"  ⚠️  Steep pressure slope: {slope:.2f} psi/sec")
    else:
        print(f"  ✅ Normal pressure slope: {slope:.2f} psi/sec")
    
    if duration > 400:
        print(f"  ⚠️  Long duration event: {duration:.0f} seconds")
    else:
        print(f"  ✅ Normal duration: {duration:.0f} seconds")
    
    print(f"\nAll Features:")
    for feat, val in features.items():
        print(f"  {feat}: {val:.2f}")


def create_prediction_report(input_df, predictions, output_path='prediction_report.json'):
    """
    Create detailed prediction report
    
    Args:
        input_df: Input DataFrame with features
        predictions: Array of predictions
        output_path: Path to save report
    """
    # Add predictions to DataFrame
    result_df = input_df.copy()
    result_df['pipi_prediction'] = predictions
    
    # Calculate statistics
    total = len(predictions)
    pipi_count = np.sum(predictions == 1)
    pipi_rate = pipi_count / total * 100
    
    # Create report
    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "summary": {
            "total_samples": int(total),
            "pipi_events": int(pipi_count),
            "normal_events": int(total - pipi_count),
            "pipi_rate_percent": float(pipi_rate)
        },
        "predictions": []
    }
    
    # Add individual predictions
    for i, row in result_df.iterrows():
        report["predictions"].append({
            "sample_id": int(i),
            "prediction": int(row['pipi_prediction']),
            "features": row.drop('pipi_prediction').to_dict()
        })
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Prediction report saved to: {output_path}")
    
    return report


if __name__ == "__main__":
    """
    Example usage:
    
    # Create sample data
    test_data = create_sample_data(n_samples=5)
    
    # Make predictions
    predictions = predict_realtime(
        endpoint_name='pipi-detection-20260203-173000',
        input_data=test_data
    )
    
    # Explain first prediction
    explain_prediction(test_data.iloc[0], predictions[0])
    
    # Create report
    report = create_prediction_report(test_data, predictions)
    """
    
    print("="*80)
    print("PIPI DETECTION - INFERENCE SCRIPT")
    print("="*80)
    print("\n⚠️  This script requires an active endpoint")
    print("   Deploy endpoint first using deploy_realtime_endpoint.py")
    print("\nDemo: Creating sample data...")
    
    # Demo: Create and display sample data
    sample_data = create_sample_data(n_samples=3)
    
    print(f"\n📊 Sample Data Created:")
    print(sample_data.to_string())
    
    print(f"\n💡 To make predictions, uncomment the code below:")
    print(f"   predictions = predict_realtime('your-endpoint-name', sample_data)")
    
    # Uncomment to actually predict:
    """
    # Replace with your endpoint name
    endpoint_name = 'pipi-detection-20260203-173000'
    
    # Make predictions
    predictions = predict_realtime(endpoint_name, sample_data)
    
    # Explain each prediction
    for i in range(len(sample_data)):
        explain_prediction(sample_data.iloc[i], predictions[i])
    
    # Generate report
    report = create_prediction_report(sample_data, predictions)
    """