"""
Train module for the machine learning model.
"""
# Data handling imports
import pandas as pd
import numpy as np

# Path configuration imports
from pathlib import Path

# Import machine learning libraries
from sklearn.model_selection import GroupShuffleSplit, KFold
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Define project root directory
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'processed'   
OUTPUT_DIR = PROJECT_ROOT / 'data'/ 'traning_set'

def load_data(file_path):
    """
    Load combined training data from pickle file.
    
    Args:
        file_path: Path to the combined data pickle file.
    Returns:
        pd.DataFrame: Combined training data.
    """
    print(f"Loading combined data from: {file_path}")
    df = pd.read_pickle(file_path)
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

def save_training_set(X_train, X_val, X_test, y_train, y_val, y_test,format):
    """_summary_

    saves training, validation and test sets on a desired format

    Args:
        X_train (_type_): _description_
        X_val (_type_): _description_
        X_test (_type_): _description_
        y_train (_type_): _description_
        y_val (_type_): _description_
        y_test (_type_): _description_
        format (_type_): _description_
    """

    # Save training set in desired format
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # save training x set
    X_train.to_pickle(OUTPUT_DIR / 'X_train.pkl')
    X_val.to_pickle(OUTPUT_DIR / 'X_val.pkl')
    X_test.to_pickle(OUTPUT_DIR / 'X_test.pkl')

    # save training y set
    y_train.to_pickle(OUTPUT_DIR / 'y_train.pkl')
    y_val.to_pickle(OUTPUT_DIR / 'y_val.pkl')
    y_test.to_pickle(OUTPUT_DIR / 'y_test.pkl')

def check_split_quality(train_df, val_df):
    """Validate the train/val split"""
    print("\n=== Split Quality Check ===")
    
    # Basic stats
    print(f"\nTrain set:")
    print(f"  Samples: {len(train_df):,}")
    print(f"  Positive: {train_df['label'].sum():,} ({train_df['label'].mean():.2%})")
    print(f"  Stages: {train_df['stage'].nunique()}")
    
    print(f"\nValidation set:")
    print(f"  Samples: {len(val_df):,}")
    print(f"  Positive: {val_df['label'].sum():,} ({val_df['label'].mean():.2%})")
    print(f"  Stages: {val_df['stage'].nunique()}")
    
    # Check for stage overlap (should be none)
    train_stages = set(train_df['stage'].unique())
    val_stages = set(val_df['stage'].unique())
    overlap = train_stages.intersection(val_stages)
    
    if overlap:
        print(f"\n⚠️  WARNING: Stage overlap detected!")
        print(f"  {len(overlap)} stages in both train and val")
        print(f"  Overlapping stages: {sorted(overlap)[:10]}")
    else:
        print("\n✅ No stage overlap - clean split!")
    
    # Check if stages are shuffled
    print(f"\nStage distribution:")
    print(f"  Train stages: {sorted(train_stages)[:10]}...")
    print(f"  Val stages: {sorted(val_stages)[:10]}...")
    
    # CRITICAL: Check if ALL positives went to one set
    print(f"\n=== CRITICAL CHECK ===")
    if train_df['label'].sum() == 0:
        print("🚨 PROBLEM: Training set has ZERO positive samples!")
        print("   All events ended up in validation set")
        return False
    
    if val_df['label'].sum() == 0:
        print("🚨 PROBLEM: Validation set has ZERO positive samples!")
        print("   All events ended up in training set")
        return False
    
    # Check positive distribution by stage
    print(f"\nPositive samples per stage:")
    print(f"TRAIN stages with positives:")
    train_pos_by_stage = train_df[train_df['label']==1].groupby('stage').size()
    if len(train_pos_by_stage) > 0:
        print(train_pos_by_stage.head(10))
    else:
        print("  None!")
    
    print(f"\nVAL stages with positives:")
    val_pos_by_stage = val_df[val_df['label']==1].groupby('stage').size()
    if len(val_pos_by_stage) > 0:
        print(val_pos_by_stage.head(10))
    else:
        print("  None!")
    
    # Class balance difference
    train_pos_rate = train_df['label'].mean()
    val_pos_rate = val_df['label'].mean()
    balance_diff = abs(train_pos_rate - val_pos_rate)
    
    if balance_diff > 0.01:  # More than 1% difference
        print(f"\n⚠️  Class imbalance difference: {balance_diff:.2%}")
        print("  Consider different random seed or stratified split")
    else:
        print(f"\n✅ Class balance similar (diff: {balance_diff:.2%})")
    
    return True

def train_model_random_forest(X_train, y_train, args):
    """Train Random Forest with class weighting"""
    print("\n=== Training Model ===")
    
    # Check training data BEFORE training
    print(f"\nTraining data check:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  Positive samples: {y_train.sum():,} ({y_train.mean():.2%})")
    print(f"  Negative samples: {(y_train == 0).sum():,} ({(y_train == 0).mean():.2%})")
    
    # Check for data issues
    print(f"\nData quality:")
    print(f"  X_train has NaN: {np.isnan(X_train).any()}")
    print(f"  X_train has Inf: {np.isinf(X_train).any()}")
    print(f"  y_train unique values: {np.unique(y_train)}")
    
    # Print hyperparameters
    print(f"\nHyperparameters:")
    print(f"  n_estimators: {args.get('n_estimators')}")
    print(f"  max_depth: {args.get('max_depth')}")
    print(f"  min_samples_split: {args.get('min_samples_split')}")
    print(f"  min_samples_leaf: {args.get('min_samples_leaf')}")
    print(f"  class_weight: balanced")
    
    print(args)

    # Train model
    model = RandomForestClassifier(
        n_estimators=args.get('n_estimators'),
        max_depth=args.get('max_depth'),
        min_samples_split=args.get('min_samples_split'),
        min_samples_leaf=args.get('min_samples_leaf'),
        class_weight= args.get('class_weight'),
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    print("\nTraining...")
    model.fit(X_train, y_train)
    print("✓ Training complete")
    
    # CHECK: What did the model learn?
    print("\n=== Model Introspection ===")
    
    # Get predictions on TRAINING set
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)
    
    print(f"\nTraining set predictions:")
    print(f"  Predicted 0s: {(y_train_pred == 0).sum():,} ({(y_train_pred == 0).mean():.2%})")
    print(f"  Predicted 1s: {(y_train_pred == 1).sum():,} ({(y_train_pred == 1).mean():.2%})")
    
    # Check probabilities
    print(f"\nPrediction probabilities (class 1):")
    print(f"  Min:  {y_train_proba[:, 1].min():.6f}")
    print(f"  Max:  {y_train_proba[:, 1].max():.6f}")
    print(f"  Mean: {y_train_proba[:, 1].mean():.6f}")
    print(f"  Median: {np.median(y_train_proba[:, 1]):.6f}")
    
    # Check if model is just predicting class 0
    if (y_train_pred == 0).all():
        print("\n🚨 PROBLEM: Model predicts ALL 0s on training data!")
        print("   This means class_weight is not working or features have no signal")
        
        # Debug: Check feature variance
        print("\nFeature variance check:")
        for i in range(X_train.shape[1]):
            var = X_train[:, i].var()
            print(f"  Feature {i}: variance = {var:.6f}")
            if var < 1e-6:
                print(f"    ⚠️  Feature {i} has near-zero variance!")
    
    elif (y_train_pred == 1).all():
        print("\n🚨 PROBLEM: Model predicts ALL 1s on training data!")
        print("   This is very unusual - likely a bug")
    
    else:
        print("\n✓ Model makes mixed predictions (good!)")
    
    # Feature importance
    print("\n=== Feature Importances ===")
    importances = model.feature_importances_
    for i, imp in enumerate(importances):
        print(f"  Feature {i}: {imp:.4f}")
    
    # Check class weights that were applied
    print("\n=== Class Weights ===")
    if hasattr(model, 'classes_'):
        print(f"  Classes: {model.classes_}")
    
    # Calculate what 'balanced' weights should be
    n_samples = len(y_train)
    n_classes = 2
    n_samples_0 = (y_train == 0).sum()
    n_samples_1 = (y_train == 1).sum()
    
    weight_0 = n_samples / (n_classes * n_samples_0)
    weight_1 = n_samples / (n_classes * n_samples_1)
    
    print(f"  Calculated weights:")
    print(f"    Class 0: {weight_0:.4f}")
    print(f"    Class 1: {weight_1:.4f}")
    print(f"    Ratio: {weight_1 / weight_0:.2f}x more weight on class 1")
    
    return model

def train_model_random_xgboost(X_train, y_train, args):
    """Train Random Forest with class weighting"""
    print("\n=== Training Model ===")
    
    # Check training data BEFORE training
    print(f"\nTraining data check:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  Positive samples: {y_train.sum():,} ({y_train.mean():.2%})")
    print(f"  Negative samples: {(y_train == 0).sum():,} ({(y_train == 0).mean():.2%})")
    
    # Check for data issues
    print(f"\nData quality:")
    print(f"  X_train has NaN: {np.isnan(X_train).any()}")
    print(f"  X_train has Inf: {np.isinf(X_train).any()}")
    print(f"  y_train unique values: {np.unique(y_train)}")
    
    # Print hyperparameters
    print(f"\nHyperparameters:")
    print(f"  n_estimators: {args.get('n_estimators')}")
    print(f"  max_depth: {args.get('max_depth')}")
    print(f"  min_samples_split: {args.get('min_samples_split')}")
    print(f"  scale_pos_weight: {args.get('scale_pos_weight')}")
  
    print(args)

    # Train model
    model = XGBClassifier(
        n_estimators=args.get('n_estimators'),
        max_depth=args.get('max_depth'),
        min_samples_split=args.get('min_samples_split'),
        scale_pos_weight=args.get('scale_pos_weight'),
        min_child_weight=args.get('min_child_weight'),
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    

    print("\nTraining...")
    model.fit(X_train, y_train)
    print("✓ Training complete")
    
    # CHECK: What did the model learn?
    print("\n=== Model Introspection ===")
    
    # Get predictions on TRAINING set
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)
    
    print(f"\nTraining set predictions:")
    print(f"  Predicted 0s: {(y_train_pred == 0).sum():,} ({(y_train_pred == 0).mean():.2%})")
    print(f"  Predicted 1s: {(y_train_pred == 1).sum():,} ({(y_train_pred == 1).mean():.2%})")
    
    # Check probabilities
    print(f"\nPrediction probabilities (class 1):")
    print(f"  Min:  {y_train_proba[:, 1].min():.6f}")
    print(f"  Max:  {y_train_proba[:, 1].max():.6f}")
    print(f"  Mean: {y_train_proba[:, 1].mean():.6f}")
    print(f"  Median: {np.median(y_train_proba[:, 1]):.6f}")
    
    # Check if model is just predicting class 0
    if (y_train_pred == 0).all():
        print("\n🚨 PROBLEM: Model predicts ALL 0s on training data!")
        print("   This means class_weight is not working or features have no signal")
        
        # Debug: Check feature variance
        print("\nFeature variance check:")
        for i in range(X_train.shape[1]):
            var = X_train[:, i].var()
            print(f"  Feature {i}: variance = {var:.6f}")
            if var < 1e-6:
                print(f"    ⚠️  Feature {i} has near-zero variance!")
    
    elif (y_train_pred == 1).all():
        print("\n🚨 PROBLEM: Model predicts ALL 1s on training data!")
        print("   This is very unusual - likely a bug")
    
    else:
        print("\n✓ Model makes mixed predictions (good!)")
    
    # Feature importance
    print("\n=== Feature Importances ===")
    importances = model.feature_importances_
    for i, imp in enumerate(importances):
        print(f"  Feature {i}: {imp:.4f}")
    
    # Check class weights that were applied
    print("\n=== Class Weights ===")
    if hasattr(model, 'classes_'):
        print(f"  Classes: {model.classes_}")
    
    # Calculate what 'balanced' weights should be
    n_samples = len(y_train)
    n_classes = 2
    n_samples_0 = (y_train == 0).sum()
    n_samples_1 = (y_train == 1).sum()
    
    weight_0 = n_samples / (n_classes * n_samples_0)
    weight_1 = n_samples / (n_classes * n_samples_1)
    
    print(f"  Calculated weights:")
    print(f"    Class 0: {weight_0:.4f}")
    print(f"    Class 1: {weight_1:.4f}")
    print(f"    Ratio: {weight_1 / weight_0:.2f}x more weight on class 1")
    
    return model


def evaluate_model(model, X_val, y_val):
    """Evaluate model on validation set"""
    print("\n=== Validation Performance ===")
    
    # Predictions
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)
    
    # Distribution check
    print(f"\nPrediction distribution:")
    print(f"  Predicted 0s: {(y_pred == 0).sum():,} ({(y_pred == 0).mean():.2%})")
    print(f"  Predicted 1s: {(y_pred == 1).sum():,} ({(y_pred == 1).mean():.2%})")
    print(f"  Actual 0s:    {(y_val == 0).sum():,} ({(y_val == 0).mean():.2%})")
    print(f"  Actual 1s:    {(y_val == 1).sum():,} ({(y_val == 1).mean():.2%})")
    
    # Check if predicting all 0s
    if (y_pred == 0).all():
        print("\n🚨 Model predicts ALL 0s on validation!")
        print("   Recall: 0%")
        print("   Model is useless - ignoring all events")
        return 0.0, 0.0, 0.0
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, 
                               target_names=['No Event', 'PIPI Event'],
                               digits=3))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_val, y_pred)
    print(f"              Predicted")
    print(f"              No      PIPI")
    print(f"Actual No    {cm[0,0]:6d}  {cm[0,1]:6d}")
    print(f"       PIPI  {cm[1,0]:6d}  {cm[1,1]:6d}")
    
    # Manual calculation to verify
    tn, fp, fn, tp = cm.ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nKey Metrics:")
    print(f"  True Positives:  {tp:,}")
    print(f"  False Positives: {fp:,}")
    print(f"  True Negatives:  {tn:,}")
    print(f"  False Negatives: {fn:,}")
    print(f"")
    print(f"  Recall:    {recall:.2%} ← Most important!")
    print(f"  Precision: {precision:.2%}")
    print(f"  F1 Score:  {f1:.3f}")
    
    # Probability distribution
    print(f"\nProbability analysis:")
    pos_proba = y_proba[:, 1]
    
    # For actual positives
    actual_pos_mask = (y_val == 1)
    if actual_pos_mask.sum() > 0:
        print(f"  Probabilities for ACTUAL positive samples:")
        print(f"    Min:    {pos_proba[actual_pos_mask].min():.4f}")
        print(f"    Max:    {pos_proba[actual_pos_mask].max():.4f}")
        print(f"    Mean:   {pos_proba[actual_pos_mask].mean():.4f}")
        print(f"    Median: {np.median(pos_proba[actual_pos_mask]):.4f}")
    
    # For actual negatives
    actual_neg_mask = (y_val == 0)
    if actual_neg_mask.sum() > 0:
        print(f"  Probabilities for ACTUAL negative samples:")
        print(f"    Min:    {pos_proba[actual_neg_mask].min():.4f}")
        print(f"    Max:    {pos_proba[actual_neg_mask].max():.4f}")
        print(f"    Mean:   {pos_proba[actual_neg_mask].mean():.4f}")
        print(f"    Median: {np.median(pos_proba[actual_neg_mask]):.4f}")
    
    # Check if meets target
    if recall >= 0.70:
        print(f"\n  ✅ Recall meets target (≥70%)")
    else:
        print(f"\n  ⚠️  Recall below target (<70%)")
    
    return recall, precision, f1

def plot_stage_results(df, model, stage_id):
    """Plot results for a specific stage"""
    import matplotlib.pyplot as plt
    
    stage_df = df[df['stage'] == stage_id].copy()
    X_stage = stage_df.drop(columns=['label', 'stage'])
    y_stage = stage_df['label']
    
    # Get predictions
    y_pred = model.predict(X_stage)
    y_proba = model.predict_proba(X_stage)[:, 1]
    
    # Plot
    plt.figure(figsize=(15, 6))
    plt.plot(stage_df['timestamp'], y_proba, label='Predicted Probability', color='blue')
    plt.scatter(stage_df['timestamp'], y_stage, label='Actual Label', color='red', marker='x')
    plt.title(f'Stage {stage_id} - Model Predictions')
    plt.xlabel('Timestamp')
    plt.ylabel('Probability / Label')
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    # Load combined data
    combined_data_path = DATA_DIR / 'features.pkl'
    data = load_data(combined_data_path)
    
    print(data.columns)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
    df=data,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_state=42
)
    save_training_set(X_train, X_val, X_test, y_train, y_val, y_test, format='pkl')

    check_split_quality(
        train_df=pd.concat([X_train, y_train], axis=1),
        val_df=pd.concat([X_val, y_val], axis=1)
    )

    print(X_train.columns)

    args = {'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'class_weight': 'balanced'}
    
    model = train_model_random_forest(X_train, y_train, args)

    recall, precision, f1 = evaluate_model(model, X_val, y_val)

    args = {'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'scale_pos_weight': 42, 
            'random_state': 42}
    
    model = train_model_random_xgboost(X_train, y_train, args)

    recall, precision, f1 = evaluate_model(model, X_val, y_val)

    plot_stage_results(data, model, 2)