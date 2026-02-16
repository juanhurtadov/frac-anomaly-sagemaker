"""
SageMaker Data Processing

"""
import pandas as pd
import numpy as np
import json
import sys
import os
import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split,GroupShuffleSplit
import traceback
import datetime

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


# # from config import Config
# from config import config_class

# Define path where the code will be strored in AWS
aws_path = '/opt/ml/processing/input/code'



# Load data
def load_data(input_path):
    """Load combined dataset"""
    df = pd.read_csv(input_path)
    print(f"Loaded data with {len(df):,} samples and {len(df.columns)} columns")
    return df

# check schema
def check_schema(df, SCHEMA):
    """
    Validate DataFrame schema against expected schema
    
    Steps:
    1. Check all required columns exist (Config.REQUIRED_COLUMNS)
    2. Check data types match (Config.EXPECTED_SCHEMA)
    3. Raise ValueError if validation fails
    4. Print success message if validation passes
    """
    print("\nValidating DataFrame schema...")

    errors=[]

    # Use the schema dictionary to validate the DataFrame
    # check if the colmun is on the dataframe
    missing_columns = set(SCHEMA.keys()) - set(df.columns)
    
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    for col, dtype in SCHEMA.items():
       if col in SCHEMA.keys():
            if df[col].dtype != dtype:
                raise ValueError(f"Column '{col}' has incorrect dtype. Expected: {dtype}, Found: {df[col].dtype}")

    if not errors:
        print("Schema validation passed!")
    else:   
        for error in errors:
            print(" - " + error)
        raise ValueError("Schema validation failed with errors.")      

# check missing values
def check_missing_values(df):
    """
    Check for excessive missing values
    
    TODO: Implement missing value check
    1. Calculate missing % for each column
    2. Print columns with missing values
    3. Raise ValueError if any column > Config.MAX_MISSING_PCT
    4. Print success message
    """

    # Calculate the mssing percentage for each column
    missing_percent = df.isna().sum() / len(df)

    # Find columns exceeding the threshold
    missing_percent_columns = missing_percent[missing_percent > config_class.MAX_MISSING_RATIO].to_frame()
    
    if not missing_percent_columns.empty:
        print("\nColumns with excessive missing values:")
        for col, pct in missing_percent_columns.itertuples():
            print(f" - {col}: {pct:.2%} missing")
        raise ValueError("Missing value check failed.")
    else:
        print("Missing value check passed!")

def check_class_balance(df):
    """
    Verify class distribution is within expected range
    
    TODO: Implement class balance check
    1. Calculate positive class rate (df[Config.TARGET].mean())
    2. Check if within Config.EXPECTED_POSITIVE_RATE range
    3. Raise ValueError if outside range
    4. Print statistics
    """

    # Check that the target label exists
    if config_class.TARGET_LABEL not in df.columns:
        raise ValueError(f"Target label '{config_class.TARGET_LABEL}' not found in DataFrame.") 
    
    positive_rate = df[config_class.TARGET_LABEL].mean()
    positive_count = df[config_class.TARGET_LABEL].sum()
    negative_count = len(df) - positive_count

    print(f"\nClass distribution:")
    print(f" - Positive rate: {positive_rate:.2%}")
    print(f" - Negative rate: {1 - positive_rate:.2%}")

    if not (config_class.EXPECTED_POSIIVE_RATE[0] <= positive_rate <= config_class.EXPECTED_POSIIVE_RATE[1]):
        raise ValueError(f"Positive class rate {positive_rate:.2%} outside expected range "
                         f"{config_class.EXPECTED_POSIIVE_RATE[0]:.2%} - {config_class.EXPECTED_POSIIVE_RATE[1]:.2%}.")
    else:
        print("Class balance check passed!")

def check_data_leakage(df):
    """
    Check for potential data leakage
    
    TODO: Implement leakage detection
    1. Check correlation between features and target
    2. Flag features with correlation > Config.LEAKAGE_CORRELATION_THRESHOLD
    3. Check for perfect class separation
    4. Raise ValueError if leakage detected
    """

    # Check correlation between features and target label
    for col in df.columns:
        if col == config_class.TARGET_LABEL:
            continue
        else:
            corr = df[col].corr(df[config_class.TARGET_LABEL])
            if abs(corr) > config_class.LEAKAGE_CORRELATION_THRESHOLD:
                raise ValueError(f"Potential data leakage detected: Feature '{col}' has high correlation "
                                 f"with target label ({corr:.2f}).")
            else:
                print('No leakage detected in feature:', col, 'Correlation:', corr)
               
    
    # check for perfect class separation
    for col in config_class.FEATURES:
        if col not in df.columns:
            continue
        pos_values = df.loc[df[config_class.TARGET_LABEL] == 1, col].unique()
        neg_values = df.loc[df[config_class.TARGET_LABEL] == 0, col].unique()
        if len(set(pos_values).intersection(set(neg_values))) == 0:
            raise ValueError(f"Potential data leakage detected: Feature '{col}' perfectly separates classes.")
        else:
            print('Perfect separation detected in feature:', col)

def check_sample_size(df):
    """
    Check if we have enough samples
    
    TODO: Implement sample size check
    1. Get total samples (len(df))
    2. Compare to Config.MIN_SAMPLES
    3. Raise ValueError if insufficient
    """
    total_samples = len(df)
    print(f"\nTotal samples: {total_samples:,}")

    if total_samples < config_class.MIN_SAMPLES:
        raise ValueError(f"Insufficient samples: {total_samples:,} found, "
                         f"minimum required is {config_class.MIN_SAMPLES:,}.")
    else:
        print("Sample size check passed!")

def create_delta_features(df):
    """
    Create delta features (change from previous timestamp)
    
    TODO: Copy from your prepare_features.py
    1. Sort by pad, well, stage, timestamp
    2. Group by pad, well, stage
    3. Calculate .diff() for pressure, rate, proppant
    4. Fill NaN with 0
    5. Return dataframe with new delta columns
    """

    sort_cols = ['pad', 'well', 'stage', 'timestamp']
    sort_cols = [col for col in sort_cols if col in df.columns]
    
    if sort_cols:
        df = df.sort_values(sort_cols)
        print(f"Sorted by: {sort_cols}")
    
    group_cols = ['pad', 'well', 'stage']
    group_cols = [col for col in group_cols if col in df.columns]
    
    if group_cols:
        group = df.groupby(group_cols)
        
        if 'down_hole_pressure' in df.columns:
            df['pressure_delta'] = group['down_hole_pressure'].diff()
            print("  ✓ Created pressure_delta (from down_hole_pressure)")
        
        if 'slurry_flow' in df.columns:
            df['rate_delta'] = group['slurry_flow'].diff()
            print("  ✓ Created rate_delta (from slurry_flow)")
        
        if 'sand_rate' in df.columns:
            df['proppant_delta'] = group['sand_rate'].diff()
            print("  ✓ Created proppant_delta (from sand_rate)")
        
        delta_cols = [col for col in df.columns if col in ['pressure_delta', 'rate_delta', 'proppant_delta']]
        if delta_cols:
            df[delta_cols] = df[delta_cols].fillna(0)
            print(f"  ✓ Filled {len(delta_cols)} delta columns (first rows = 0)")
    
    return df

def handle_missing_values(df, strategy='drop_cols'):
    """
    Handle missing values by imputation
    """
    missing_pct = df.isnull().sum() / len(df)
    
    if strategy == 'drop_cols':
        cols_to_drop = missing_pct[missing_pct > 0.4].index.tolist()
        
        if cols_to_drop:
            print(f"Dropping {len(cols_to_drop)} columns with >40% missing")
            df = df.drop(columns=cols_to_drop)
        else:
            print("No columns with >40% missing")
        
        df = df.ffill()
        df = df.bfill()
        
    elif strategy == 'ffill':
        df = df.ffill()
        df = df.bfill()
        print("Forward filled all missing values")
        
    elif strategy == 'mean':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        print(f"Mean imputed {len(numeric_cols)} numeric columns")
    
    remaining_missing = df.isnull().sum().sum()
    print(f"Remaining missing values: {remaining_missing}")
    
    if remaining_missing > 0:
        print("⚠️  WARNING: Still have missing values!")
    else:
        print("✅ No missing values remaining")
    
    return df

def split_data(df,train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """_summary_
    
    split the data into training and testing sets.

    Args:
        df (_type_): _description_
        test_size (float, optional): _description_. Defaults to 0.2.
        random_state (int, optional): _description_. Defaults to 42.
    """
    X = df.drop(columns=['label'])
    y = df['label']

    # Step 1: Split into train and temp (val+test)
    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=random_state)
    train_idx, temp_idx = next(gss1.split(X, y, groups=df['stage']))
    
    X_train = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx]
    y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
    
    X_temp = X.iloc[temp_idx] if hasattr(X, 'iloc') else X[temp_idx]
    y_temp = y.iloc[temp_idx] if hasattr(y, 'iloc') else y[temp_idx]
    df_temp = df.iloc[temp_idx]
    
    # Step 2: Split temp into val and test
    # Calculate what proportion of temp should be validation
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_ratio_adjusted, random_state=random_state)
    val_idx, test_idx = next(gss2.split(X_temp, y_temp, groups=df_temp['stage']))
    
    X_val = X_temp.iloc[val_idx] if hasattr(X_temp, 'iloc') else X_temp[val_idx]
    y_val = y_temp.iloc[val_idx] if hasattr(y_temp, 'iloc') else y_temp[val_idx]
    
    X_test = X_temp.iloc[test_idx] if hasattr(X_temp, 'iloc') else X_temp[test_idx]
    y_test = y_temp.iloc[test_idx] if hasattr(y_temp, 'iloc') else y_temp[test_idx]
    
    # Get stage information for each split
    train_stages = sorted(df.iloc[train_idx]['stage'].unique())
    val_stages = sorted(df_temp.iloc[val_idx]['stage'].unique())
    test_stages = sorted(df_temp.iloc[test_idx]['stage'].unique())
    
    print("="*70)
    print("SPLIT SUMMARY")
    print("="*70)
    print(f"Training stages: {train_stages}")
    print(f"  - Number of stages: {len(train_stages)}")
    print(f"  - Number of samples: {len(X_train)}")
    print(f"  - Percentage: {len(X_train)/len(X)*100:.1f}%")
    print()
    print(f"Validation stages: {val_stages}")
    print(f"  - Number of stages: {len(val_stages)}")
    print(f"  - Number of samples: {len(X_val)}")
    print(f"  - Percentage: {len(X_val)/len(X)*100:.1f}%")
    print()
    print(f"Testing stages: {test_stages}")
    print(f"  - Number of stages: {len(test_stages)}")
    print(f"  - Number of samples: {len(X_test)}")
    print(f"  - Percentage: {len(X_test)/len(X)*100:.1f}%")
    print("="*70)
    
    # Verify no stage overlap
    assert len(set(train_stages) & set(val_stages)) == 0, "Train and val stages overlap!"
    assert len(set(train_stages) & set(test_stages)) == 0, "Train and test stages overlap!"
    assert len(set(val_stages) & set(test_stages)) == 0, "Val and test stages overlap!"
    print("✓ No stage overlap detected")
    print("="*70)
    
    return X_train, X_val, X_test, y_train, y_val, y_test    

def save_outputs(X_train, X_val, X_test, y_train, y_val, y_test, output_path):
    """
    Save processed data
    
    Args:
        output_path: Where to save (local or container path)
                     - Local: C:\...\data\processed_pipeline\
                     - SageMaker: /opt/ml/processing/output/
    """
    print(f"\n{'='*70}")
    print(f"SAVING OUTPUTS")
    print(f"{'='*70}")
    print(f"Output path: {output_path}")
    
    # Create output directories
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save train
    train_df = pd.concat([X_train, y_train], axis=1)
    train_path = output_dir / 'train' / 'train.csv'
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    print(f" Saved train: {train_path} ({len(train_df):,} samples)")
    
    # Save validation
    val_df = pd.concat([X_val, y_val], axis=1)
    val_path = output_dir / 'val' / 'val.csv'
    val_path.parent.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(val_path, index=False)
    print(f" Saved validation: {val_path} ({len(val_df):,} samples)")
    
    # Save test
    test_df = pd.concat([X_test, y_test], axis=1)
    test_path = output_dir / 'test' / 'test.csv'
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(test_path, index=False)
    print(f"Saved test: {test_path} ({len(test_df):,} samples)")
    
    # Save preprocessing report
    report = {
        'status': 'SUCCESS',
        'timestamp': pd.Timestamp.now().isoformat(),
        'input_samples': len(X_train) + len(X_val) + len(X_test),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'features': list(X_train.columns),
        'positive_rate': {
            'train': float(y_train.mean()),
            'val': float(y_val.mean()),
            'test': float(y_test.mean())
        }
    }
    
    report_path = output_dir / 'preprocessing_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved report: {report_path}")
    
    print(f"\nAll outputs saved to: {output_path}")


if __name__ == "__main__":

    """
    Main proprocessing pipeline
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-size', type=float, default=0.15)
    parser.add_argument('--val-size', type=float, default=0.15)
    args, _ = parser.parse_known_args()

    
    ROOT_DIRECTORY = Path(__file__).parent.parent
    print('ROOT_DIRECTORY:', ROOT_DIRECTORY)

    # Sagemaker paths
    input_path = '/opt/ml/processing/input/all_pads_combined.csv'
    output_path = '/opt/ml/processing/output'

    # local files
    # input_path = ROOT_DIRECTORY / 'data' / 'combined' / 'all_pads_combined.pkl'
    # output_path = ROOT_DIRECTORY / 'data' / 'training_set'
    


    try:
        # load data

        data = load_data(input_path)

        # filter data based on raw fields
        data = data[config_class.RAW_FIELDS + ['label']]

        # print basic info of the data
        print(f' Loaded {len(data):,} samples with {len(data.columns)} columns')
        print(f" Memory usage: {data.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB")
        
        # quality checks
        check_schema(data, config_class.EXPECTED_SCHEMA)

        # check missing values
        check_missing_values(data)

        # check class balance
        check_class_balance(data)

        # Check correlation for data leakage
        check_data_leakage(data)

        # check sample size
        check_sample_size(data)

        # Create features
        feature_df = create_delta_features(data)

        # Handle missing values
        feature_df = handle_missing_values(feature_df, strategy='drop_cols')

        # split data into train and test
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df=feature_df,
                                                                    train_ratio=0.7,
                                                                    val_ratio=0.15,
                                                                    test_ratio=0.15,
                                                                    random_state=42)
        # Save processed data
        save_outputs(X_train, X_val, X_test, y_train, y_val, y_test, output_path=output_path)

    except Exception as e:
        print(traceback.format_exc())