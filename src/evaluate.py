"""
SageMaker Model Evaluation

This script runs after training to decide if the model shouls be deployed

input: trained model + test data
output: evaluation.json with APPROVE/REJECT decision

"""

import json
import pandas as pd
import numpy as np
import sys
import argparse
from pathlib import Path
import joblib
from sklearn import metrics
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score
)
import datetime
import os
import tarfile

# Setup Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# aws path
aws_path ='opt/ml/code'

class config_class:
    """Configuration for PIPI Detection ML Pipeline"""

    # AWS Settings
    AWS_REGION = 'us-east-1'

    # Sagemaker excecution role
    SAGEMAKER_ROLE = os.environ.get('SAGEMAKER_ROLE',
                                     'arn:aws:iam::313809440919:role/juan-ml')
    
    # Sagemaker instances
    PROCESESSING_INSTANCE = 'ml.t3.medium'
    TRAINING_INSTANCE = 'ml.m5.large' 
    INFERENCE_INSTANCE = 'ml.m5.medium'


    # Set S3 bucket for data storage
    S3_BUCKET = 'juan-frac-ml-2025'

    # Define data paths
    # aws s3 ls -> bucket and inside the bucket I'll add the paths

    S3_RAW__DATA = f's3://{S3_BUCKET}/raw-data/'
    S3_PROCESSED_DATA = f's3://{S3_BUCKET}/processed-data/'
    S3_MODELS = f's3://{S3_BUCKET}/models/'
    S3_RESULTS = f's3://{S3_BUCKET}/results/'

    # raw_fields
    RAW_FIELDS = [
        'down_hole_pressure',
        'slurry_flow',
        'sand_rate',
        'stage'    ]


    # Features to be used for training
    ENGINEERED_FEATURES =   [
        'pressure_delta',
        'rate_delta',
        'proppant_delta',
    ]

    FEATURES = RAW_FIELDS + ENGINEERED_FEATURES
    # Target label
    TARGET_LABEL = 'label'

    # column schema
    EXPECTED_SCHEMA = {'down_hole_pressure': 'float64',
        'slurry_flow': 'float64',
        'sand_rate': 'float64'}
    
    # Data quality checks
    MAX_MISSING_RATIO = 0.1  # Maximum allowed missing data ratio per feature
    MIN_SAMPLES = 100000  # Minimum number of samples required
    EXPECTED_POSIIVE_RATE = (0.015,0.030) # 1.5% to 3.0%
    LEAKAGE_CORRELATION_THRESHOLD = 0.8  # Threshold for feature-target correlation indicating leakage

    # Model parameters
    MODEL_PARAMS = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1,
    }

    # Evaluation thresholds
    MIN_RECALL = 0.70 # deploy if recall >= 70%
    MIN_PRECISION = 0.05 # deploy if precision < 5%
    MIN_LATENCY_MS = 100 # Fail if p95 latency > 100ms

    # Drift detection thresholds
    DATA_DRIFT_THRESHOLD = 0.10 # KL divergence threshold
    PERFORMANCE_DRIFT_THRESHOLD = 0.05 # 5% performance drop threshold

    # Monitoring
    CLOUDWATCH_NAMESPACE = 'PIPI-Detection'
    ALARM_EMAIL = 'jfhurtado89@gmail.com'
    
    # versioning
    @staticmethod
    def get_timestamp():
        """Get current timestamp for versioning"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")


# import config paramters
# from src.config import config_class

def load_model_and_data(model_dir, test_dir):
    """
    Load trained model and test data
    
    TODO:
    1. Load model using joblib.load()
    2. Load test.csv
    3. Separate X_test and y_test
    4. Print shapes
    5. Return model, X_test, y_test
    """    
    # ===== LOAD MODEL =====
    print(f"\n📂 Model directory: {model_dir}")
    print("Files in model directory:")
    for f in os.listdir(model_dir):
        print(f"  - {f}")
    
    # Extract model.tar.gz
    tar_path = os.path.join(model_dir, 'model.tar.gz')
    if os.path.exists(tar_path):
        print(f"\n📦 Extracting {tar_path}...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=model_dir)
        print("✅ Extracted!")
        
        print("\nFiles after extraction:")
        for f in os.listdir(model_dir):
            print(f"  - {f}")
    
    # Load model.joblib
    model_file = os.path.join(model_dir, 'model.joblib')
    print(f"\n📥 Loading model from: {model_file}")
    model = joblib.load(model_file)
    print(f"✅ Model loaded: {type(model)}")
    
    # ===== LOAD TEST DATA =====
    print(f"\n📂 Test directory: {test_dir}")
    print("Files in test directory:")
    for f in os.listdir(test_dir):
        print(f"  - {f}")
    
    # Find CSV file
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.csv')]
    if not test_files:
        raise FileNotFoundError(f"No CSV files in {test_dir}")
    
    test_file = os.path.join(test_dir, test_files[0])
    print(f"\n📥 Loading test data from: {test_file}")
    test_df = pd.read_csv(test_file)
    print(f"✅ Test data: {len(test_df):,} rows × {len(test_df.columns)} columns")
    
    # Separate features and target
    X_test = test_df[config_class.FEATURES]
    y_test = test_df[config_class.TARGET_LABEL]  
    
    print(f"\nFeatures shape: {X_test.shape}")
    print(f"Target shape: {y_test.shape}")
    print(f"Positive samples: {y_test.sum():,} ({y_test.sum()/len(y_test)*100:.1f}%)")

    return model, X_test, y_test

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test set
    
    TODO:
    1. Get predictions (y_pred and y_proba)
    2. Calculate all metrics (recall, precision, F1, ROC AUC)
    3. Get confusion matrix
    4. Print all metrics
    5. Return metrics dictionary
    """

    # TODO: Your code here
    
    # Get predictions
    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)[:, 1]

    # calcualte metrics
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # print confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # return metrics in dictionary
    metrics = {
        'test_recall': recall,
        'precision': precision,
        'f1_score': f1,
        'confusion_matrix': cm.tolist()  # convert to list for JSON serialization
    }

    return metrics

def make_deployment_decision(metrics):
    """
    Decide if model should be deployed
    
    TODO:
    1. Check if recall >= Config.MIN_RECALL
    2. Check if precision >= Config.MIN_PRECISION (if defined)
    3. Print decision reasoning
    4. Return "APPROVE" or "REJECT"
    """
 
    # Your code here
    min_recall = config_class.MIN_RECALL
    min_precision = config_class.MIN_PRECISION
    recall = metrics['test_recall']
    precision = metrics['precision']
    decision = "REJECT"

    if recall >= min_recall and precision >= min_precision:
        decision = "APPROVE"
        print(f"Model APPROVED: Recall {recall:.4f} >= {min_recall} and Precision {precision:.4f} >= {min_precision}")

    return decision


def save_evaluation_results(metrics, decision, save_path):
    # Extract confusion matrix values
    cm = metrics['confusion_matrix']
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    
    # Create flat JSON structure (PropertyFile needs top-level fields)
    evaluation = {
        "decision": decision,
        "test_recall": float(metrics['test_recall']),
        "test_precision": float(metrics['precision']),
        "test_f1": float(metrics['f1_score']),
        "threshold": 0.70,  # Your recall threshold
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "test_samples": int(tn + fp + fn + tp),
        "positive_samples": int(tp + fn),
        "negative_samples": int(tn + fp)
    }

    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save JSON
    print(f"\n💾 Saving evaluation to: {save_path}")
    with open(save_path, 'w') as f:
        json.dump(evaluation, f, indent=2)
    
    print("✅ Evaluation saved!")
    print(f"\n📄 Evaluation JSON:")
    print(json.dumps(evaluation, indent=2))
    
    # Verify file was written
    if os.path.exists(save_path):
        size = os.path.getsize(save_path)
        print(f"\n✅ File written: {save_path} ({size} bytes)")
    else:
        print(f"\n❌ WARNING: File not found at {save_path}!")

if __name__ == "__main__":
    
    # load model and data
    # model_path = PROJECT_ROOT / 'models' / 'random_forest.joblib'
    # test_path = PROJECT_ROOT / 'data' / 'training_set' / 'test'/'test.csv'
    # save_path = PROJECT_ROOT / 'evaluation' / 'evaluation.json'

    model_dir = '/opt/ml/processing/input/model'
    test_dir = '/opt/ml/processing/input/test'
    save_path = '/opt/ml/processing/output/evaluation.json'

    model, X_test, y_test = load_model_and_data(model_dir, test_dir)
    metrics_ = evaluate_model(model, X_test, y_test)

    decision = make_deployment_decision(metrics_)

    save_evaluation_results(metrics_, decision, save_path)