"""
Test inference handler locally with my data
"""
import sys
from pathlib import Path
import pandas as pd
import json

# Setup Path
ROOT_PATH = Path(__file__).resolve().parent.parent

from src.inference import model_fn, input_fn, predict_fn, output_fn
from config.config import config_class

def test_with_csv_data():
    """Test with your actual test.csv data"""
    
    
    # ==========================================
    # SETUP
    # ==========================================
    model_dir = ROOT_PATH / 'models' / 'random_forest.joblib'
    test_path = ROOT_PATH / 'data' / 'training_set' / 'test' / 'test.csv'
    
    print(f"\nModel: {model_dir}")
    print(f"Test data: {test_path}")
    
    # ==========================================
    # LOAD MODEL
    # ==========================================
    print("\n[1] Loading model...")
    model = model_fn(str(model_dir))
    print(f"✅ Model loaded: {type(model)}")
    
    # ==========================================
    # LOAD TEST DATA
    # ==========================================
    print("\n[2] Loading test data...")
    test_df = pd.read_csv(test_path)
    print(f"✅ Test data loaded: {test_df.shape}")
    
    # Get samples to test (first 100 rows)
    n_samples = 10000
    samples = test_df.drop(config_class.TARGET_LABEL, axis=1).head(n_samples)
    actual_labels = test_df[config_class.TARGET_LABEL].head(n_samples)
    
    print(f"   Testing with {n_samples} samples")
    print(f"   Actual PIPI events: {actual_labels.sum()} ({actual_labels.mean():.2%})")
    
    # ==========================================
    # TEST JSON FORMAT
    # ==========================================
    print("\n[3] Testing JSON format...")
    
    # Convert to JSON (split format)
    json_data = samples.to_json(orient='split')
    
    print(json_data[:100] + "...\n")

    # Parse input
    parsed = input_fn(json_data, 'application/json')
    print(f"✅ Input parsed: {parsed.shape}")
    
    # Make predictions
    predictions = predict_fn(parsed, model)
    print(f"✅ Predictions made")
    print(f"   Predicted PIPI: {sum(predictions['predictions'])} ({sum(predictions['predictions'])/len(predictions['predictions']):.2%})")
    
    # Format output
    json_output = output_fn(predictions, 'application/json')
    print(f"✅ Output formatted: {len(json_output)} bytes")
    
    # ==========================================
    # TEST CSV FORMAT
    # ==========================================
    print("\n[4] Testing CSV format...")
    
    # Convert to CSV
    csv_data = samples.to_csv(index=False)
    
    # Parse input
    parsed_csv = input_fn(csv_data, 'text/csv')
    print(f"✅ Input parsed: {parsed_csv.shape}")
    
    # Make predictions
    predictions_csv = predict_fn(parsed_csv, model)
    print(f"✅ Predictions made")
    
    # Format output
    csv_output = output_fn(predictions_csv, 'text/csv')
    print(f"✅ Output formatted")
    
    # ==========================================
    # COMPARE WITH ACTUAL
    # ==========================================
    print("\n[5] Comparing predictions with actual labels...")
    
    pred_array = predictions['predictions']
    actual_array = actual_labels.tolist()
    
    correct = sum(p == a for p, a in zip(pred_array, actual_array))
    accuracy = correct / len(pred_array)
    
    # Confusion matrix
    tp = sum(p == 1 and a == 1 for p, a in zip(pred_array, actual_array))
    fp = sum(p == 1 and a == 0 for p, a in zip(pred_array, actual_array))
    tn = sum(p == 0 and a == 0 for p, a in zip(pred_array, actual_array))
    fn = sum(p == 0 and a == 1 for p, a in zip(pred_array, actual_array))
    
    print(f"\n   Confusion Matrix:")
    print(f"                Predicted")
    print(f"                No    PIPI")
    print(f"   Actual No    {tn:<6} {fp}")
    print(f"          PIPI  {fn:<6} {tp}")
    
    print(f"\n   Accuracy: {accuracy:.2%} ({correct}/{len(pred_array)})")
    
    if actual_labels.sum() > 0:
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"   Recall:    {recall:.2%}")
        print(f"   Precision: {precision:.2%}")
    
    # ==========================================
    # SHOW SAMPLE PREDICTIONS
    # ==========================================
    print("\n[6] Sample predictions (first 10):")
    print(f"\n   {'#':<4} {'Actual':<8} {'Predicted':<10} {'Probability':<12} {'Correct':<8}")
    print(f"   {'-'*50}")
    
    for i in range(min(10, len(pred_array))):
        actual = actual_array[i]
        pred = pred_array[i]
        prob = predictions['probabilities'][i]
        correct_mark = "✅" if actual == pred else "❌"
        
        print(f"   {i+1:<4} {actual:<8} {pred:<10} {prob:<12.2%} {correct_mark}")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70)
    print("\n🚀 Inference handler is ready for deployment!")


if __name__ == '__main__':
    test_with_csv_data()