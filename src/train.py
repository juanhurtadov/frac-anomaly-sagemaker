"""
SageMaker Training Job: Train Random Forest Model for Anomaly Detection

This script will run inside a SageMake Training container.

Input: Processed train/val data from S3
Output: Trained model artifacts to S3

"""
# Import libraries

# Data manipulation
import datetime 
import pandas as pd
import numpy as np

# system libraries
import argparse
import os
import json
import sys
from pathlib import Path
import joblib

# ML libraries
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score

)


# Define project ROOT
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add sagemake path
aws_path ='opt/ml/code'

#import config paramters
from config import config_class

def load_data(train_path, val_path):
    """
    Load training and validation data
    
    TODO: Implement data loading
    1. Load train.csv and validation.csv
    2. Separate features and target
    3. Print data shapes and class distributions
    4. Return X_train, y_train, X_val, y_val, X_test, y_test
    """

    """Load training and validation data"""
    
    print(f"Loading training data from {train_path}...")
    train_df = pd.read_csv(train_path)
    print(f"✅ Train: {len(train_df)} rows")
    
    print(f"Loading validation data from {val_path}...")
    val_df = pd.read_csv(val_path)
    print(f"✅ Validation: {len(val_df)} rows")
    
    # Separate features and target
    from config import config_class
    
    X_train = train_df[config_class.FEATURES]
    y_train = train_df[config_class.TARGET_LABEL]
    
    X_val = val_df[config_class.FEATURES]
    y_val = val_df[config_class.TARGET_LABEL]
    
    
    print(f"\nClass distribution:")
    print(f"  Train: {y_train.mean():.2%} positive ({y_train.sum():,} / {len(y_train):,})")
    print(f"  Val:   {y_val.mean():.2%} positive ({y_val.sum():,} / {len(y_val):,})")


    return X_train, y_train, X_val, y_val

def train_model(X_train, y_train):
    """
    Train RandomForest classifier
    
    TODO:
    1. Get hyperparameters (use hyperparameters arg or Config.MODEL_PARAMS)
    2. Print hyperparameters being used
    3. Create RandomForestClassifier with params
    4. Fit model on X_train, y_train
    5. Print training time
    6. Return trained model
    """
    print(f"\n{'='*70}")
    print(f"TRAINING MODEL")
    print(f"{'='*70}")
    
    # TODO: Your code here
    
    # get hyperparameters
    hyperparameters = config_class.MODEL_PARAMS
    
    print("Model hyperparameters:")
    print(hyperparameters)

    # Define random forest model
    rf_classfier = RandomForestClassifier(**hyperparameters)
    
    print('initial time')
    initial_time = datetime.datetime.now()

    # Fit model
    rf_classfier.fit(X_train, y_train) 

    print('end time')

    end_time = datetime.datetime.now()

    total_training_time = end_time - initial_time

    print(f"Total training time: {total_training_time.seconds:.2f} seconds")

    return rf_classfier


def evaluate_model(model, X_train, y_train, X_val, y_val):
    """
    Evaluate model on train and validation sets
    
    TODO:
    1. Get predictions on train set (y_train_pred)
    2. Calculate train metrics (recall, precision, F1)
    3. Get predictions on val set (y_val_pred, y_val_proba)
    4. Calculate val metrics (recall, precision, F1, ROC AUC)
    5. Print confusion matrix
    6. Print feature importances (top 10)
    7. Return metrics dictionary with all values
    """
    # Predictions on train set
    y_pred = model.predict(X_train)

    # Calculate train metrics
    train_recall = recall_score(y_train, y_pred)
    train_precision = precision_score(y_train, y_pred)
    train_f1 = f1_score(y_train, y_pred)

    print(train_precision)
    print(train_recall)
    print(train_f1)

    # Predictions on val set
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]

    # Calculate val metrics
    val_recall = recall_score(y_val, y_val_pred)
    val_precision = precision_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred)
    val_roc_auc = roc_auc_score(y_val, y_val_proba)

    # Print confusion matrix
    print("\nConfusion Matrix (Validation Set):")
    cm = confusion_matrix(y_val, y_val_pred)
    print(cm)

    # Print feature importances
    feature_importances = model.feature_importances_
    feature_names = X_train.columns
    feat_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importances
    }).sort_values(by='importance', ascending=False)

    print("\nTop 10 Feature Importances:")
    print(feat_imp_df.head(10))

    # Compile metrics
    metrics = {
        'train_recall': train_recall,
        'train_precision': train_precision,
        'train_f1': train_f1,
        'val_recall': val_recall,
        'val_precision': val_precision,
        'val_f1': val_f1,
        'val_roc_auc': val_roc_auc
    }

    return metrics


def save_model(model, save_path):
    """
    Save trained model to specified path
    """
 
    os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
    joblib.dump(model, save_model_path)
    print(f"Model saved to: {save_path}")


if __name__ == "__main__":
    
    
    train_dir = '/opt/ml/input/data/train'           # Channel "train"
    val_dir = '/opt/ml/input/data/validation'        # Channel "validation"
    model_dir = '/opt/ml/model'                      # Where to save model
    
    # Files are inside these directories
    train_path = f'{train_dir}/train.csv'
    val_path = f'{val_dir}/val.csv'
    # Note: test is NOT used in training! Only in evaluation step
    
    print("="*80)
    print("LOADING DATA")
    print("="*80)
    print(f"Train path: {train_path}")
    print(f"Val path: {val_path}")
    print(f"Model output: {model_dir}")
    
    # Load data (remove test from training!)
    X_train, y_train, X_val, y_val = load_data(train_path, val_path)
    
    # Train
    print("\n" + "="*80)
    print("TRAINING")
    print("="*80)
    model = train_model(X_train, y_train)
    
    # Evaluate on train and val
    print("\n" + "="*80)
    print("EVALUATION")
    print("="*80)
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val)
    
    # Save to SageMaker model directory
    print("\n" + "="*80)
    print("SAVING MODEL")
    print("="*80)
    save_model_path = f'{model_dir}/model.joblib'  # ✅ SageMaker path!
    save_model(model, save_model_path)
    
    print("\n✅ TRAINING COMPLETE!")