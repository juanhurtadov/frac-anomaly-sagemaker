'''
Central configuration for PIP Detection Pipeline

This file contains All the hyperparamteres, the paths and settings

'''
import os
from datetime import datetime
from pathlib import Path


# Create class config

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

