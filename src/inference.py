"""
SageMaker inference Handle

This script runs inside the sagemnaker endpoint container

It handles real-time prediction requests

SageMaker calls thse functions in order

1. model_fn() - Load model once a container is started
2. input_fn - Parse incoming request data
3. predict_fn() - Make prediction
4. output_fn() - Formmat response data

"""

import pandas as pd
import numpy as np
import json
import sys
import os
import joblib
from pathlib import Path
import io

# Setup Path
ROOT_PATH = Path(__file__).resolve().parent.parent

# aws sagemaker path
MODEL_PATH = os.environ.get('MODEL_DIR', '/opt/ml/model')

from src.config import config_class

TARGET = config_class.TARGET_LABEL
FEATURES = config_class.FEATURES

def model_fn(MODEL_PATH):
    """
    Load model from disk
    
    SageMaker calls this ONCE when container starts.
    Model stays in memory for fast predictions.
    
    TODO:
    1. Construct path to model.joblib (model_dir / 'model.joblib')
    2. Check if file exists
    3. Load model using joblib.load()
    4. Print confirmation with model type
    5. Return model object
    
    Args:
        model_dir: Directory containing model.joblib (str)
        
    Returns:
        Loaded sklearn model
    """

    # load model
    model = joblib.load(MODEL_PATH)  
    
    # print confirmation
    print(f"Model loaded from {MODEL_PATH}: {type(model)}")

    return model
    
def input_fn(request_body, request_content_type):
    """
    Parse incoming request data
    
    SageMaker calls this to convert HTTP request into DataFrame.
    Supports JSON and CSV formats.
    
    TODO:
    1. Handle 'application/json' content type:
       - Parse JSON string
       - Convert to DataFrame
       - Handle both dict and list formats
    2. Handle 'text/csv' content type:
       - Parse CSV string
       - Convert to DataFrame
    3. Validate required features exist
    4. Select and order columns correctly (FEATURES only)
    5. Print shape for debugging
    6. Return DataFrame
    
    Args:
        request_body: Raw request (str or bytes)
        request_content_type: MIME type (str)
        
    Returns:
        pandas DataFrame with features
    """

    # look at the request body and request_content_type
    if request_content_type == 'application/json':
        # parse the json string
        json_data = json.loads(request_body)

        if isinstance(json_data, dict) and 'data' in json_data and 'columns' in json_data:
            # Split format
            df = pd.DataFrame(json_data['data'], columns=json_data['columns'])
        elif isinstance(json_data, dict):
            # Single record
            df = pd.DataFrame.from_dict([json_data])  # or pd.DataFrame([json_data])
        elif isinstance(json_data, list):
            # List of records
            df = pd.DataFrame.from_dict(json_data)
        else:
            raise ValueError(f"Unsupported JSON format: {type(json_data)}")
    elif request_content_type == 'text/csv':
        # parse the csv string
        df = pd.read_csv(io.StringIO(request_body))  


    missing_features = set(config_class.FEATURES) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")  

    # select and order columns
    input_data = df[config_class.FEATURES]

    return input_data

def predict_fn(input_data, model):
    """
    Make predictions using the loaded model
    
    Args:
        input_data: DataFrame from input_fn() with Config.FEATURES columns
        model: Loaded RandomForestClassifier from model_fn()
    
    Returns:
        Dictionary with:
        - 'predictions': List of integers (0 or 1)
        - 'probabilities': List of floats (probability of class 1)
    """

    # make predicitions using the model
    predictions = model.predict(input_data)

    # get prediction probabilities for class 1
    probabilities = model.predict_proba(input_data)[:, 1]

    # print prediction summary
    print(f"\nPrediction Summary:")
    print(f"  Total predictions: {len(predictions)}")
    print(f"  PIPI detected (1): {predictions.sum()} ({predictions.mean():.2%})")
    print(f"  No PIPI (0):       {(predictions == 0).sum()} ({(predictions == 0).mean():.2%})")
    print(f"  Probability range: {probabilities.min():.4f} - {probabilities.max():.4f}")
    print(f"  Mean probability:  {probabilities.mean():.4f}")
    
    # create results dictionary
    results = {
        'predictions': predictions.tolist(),
        'probabilities': probabilities.tolist()
    }

    return results

def output_fn(prediction, response_content_type):
    """
    Format prediction results for HTTP response
    
    Args:
        prediction: Dictionary from predict_fn()
                {'predictions': [0, 1, 0], 'probabilities': [0.15, 0.87, 0.23]}
        response_content_type: Desired output format ('application/json' or 'text/csv')
    
    Returns:
        Formatted string (JSON or CSV) ready for HTTP response
    """
    if response_content_type == 'application/json':
        # convert to json string
        response_body = json.dumps(prediction)
    elif response_content_type == 'text/csv':
        # convert to csv string
        output_df = pd.DataFrame(prediction)
        response_body = output_df.to_csv(index=False)
    else:
        raise ValueError(f"Unsupported response content type: {response_content_type}")

    return response_body
if __name__ == "__main__":

    MODEL_PATH = ROOT_PATH / 'models' / 'random_forest.joblib'

    # test model_fn
    model = model_fn(MODEL_PATH)
    
    input_data = input_fn(request_body='{"feature1": 5.1, "feature2": 3.5, "feature3": 1.4, "feature4": 0.2}',
                          request_content_type='application/json')

    results = predict_fn(input_data, model)

    output = output_fn(results, response_content_type='application/json')
    print(output)