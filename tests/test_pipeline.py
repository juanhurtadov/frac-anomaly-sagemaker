'''
Central configuration for PIP Detection Pipeline

This file contains All the hyperparamteres, the paths and settings

'''
import os
from datetime import datetime
from pathlib import Path


# Create class config

class Config:
    """Configuration for PIPI Detection ML Pipeline"""

    # AWS Settings
    AWS_REGION = 'us-east-1'

    # Sagemaker excecution role
    SAGEMAKER_ROLE = os.environ.get('SAGEMAKER_ROLE',
                                     'arn:aws:iam::313809440919:role/SageMakerExecutionRole')
    
    # Set S3 bucket for data storage
    S3_BUCKET = 'juan-frac-ml-2025'

    # Define data paths
    S3_RAW__DATA = f''