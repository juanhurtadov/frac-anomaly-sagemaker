"""
Feature preparation for PIPI detection
Loads combined data, adds stage_number feature, handles missing values
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def load_data(input_path):
    """Load combined dataset"""
    df = pd.read_pickle(input_path)
    print(f"Loaded data with {len(df):,} samples and {len(df.columns)} columns")
    return df


def check_data_quality(df):
    """Check missing values and data quality"""
    print("\n=== Data Quality Check ===")
    print(f"Total samples: {len(df):,}")
    
    if 'label' in df.columns:
        positive_count = df['label'].sum()
        positive_pct = positive_count / len(df) * 100
        print(f"Positive class: {positive_count:,} ({positive_pct:.2f}%)")
    
    print("\nMissing values per column:")
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    
    has_missing = False
    for col in missing_counts.index:
        if missing_counts[col] > 0:
            has_missing = True
            print(f"  {col}: {missing_counts[col]:,} ({missing_pct[col]:.2f}%)")
    
    if not has_missing:
        print("  No missing values found!")
    
    if 'stage' in df.columns:
        stage_counts = df['stage'].value_counts().sort_index()
        print(f"\nStage distribution (first 10 stages):")
        for stage, count in stage_counts.head(10).items():
            print(f"  Stage {stage}: {count:,}")
        print(f"Total unique stages: {df['stage'].nunique()}")


def create_delta_features(df):
    """Create delta features (change from previous timestamp)"""
    print("\n=== Creating Delta Features ===")
    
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


def create_time_in_event_feature(df):
    """
    Create time-in-event counter based on labels
    
    Counts consecutive timestamps where label = 1
    
    Example:
    - If 6 consecutive timestamps have label=1:
      Row 1: time_in_event = 1  (10 sec into event)
      Row 2: time_in_event = 2  (20 sec into event)
      ...
      Row 6: time_in_event = 6  (60 sec into event)
    
    - If label = 0:
      time_in_event = 0 (reset)
    
    This helps model learn:
    - Real events: time_in_event = 6-18 (1-3 minutes)
    - Spurious spikes: time_in_event < 3 (< 30 seconds)
    """
    print("\n=== Creating Time-in-Event Feature ===")
    
    # Check if label exists
    if 'label' not in df.columns:
        print("⚠️  Cannot create time_in_event: 'label' column not found!")
        return df
    
    # Sort data to ensure proper temporal ordering
    sort_cols = ['pad', 'well', 'stage', 'timestamp']
    sort_cols = [col for col in sort_cols if col in df.columns]
    
    if sort_cols:
        df = df.sort_values(sort_cols)
        print(f"Sorted by: {sort_cols}")
    
    # Initialize counter
    df['time_in_event'] = 0
    
    # Calculate counter for each group (pad, well, stage)
    group_cols = ['pad', 'well', 'stage']
    group_cols = [col for col in group_cols if col in df.columns]
    
    print(f"Calculating consecutive positive labels for each group...")
    
    if group_cols:
        for name, group in df.groupby(group_cols):
            indices = group.index
            counter = 0
            counters = []
            
            for idx in indices:
                if df.loc[idx, 'label'] == 1:
                    counter += 1  # Increment if label is positive
                else:
                    counter = 0   # Reset if label is 0
                counters.append(counter)
            
            df.loc[indices, 'time_in_event'] = counters
    else:
        # Fallback: calculate without grouping
        counter = 0
        counters = []
        for idx in df.index:
            if df.loc[idx, 'label'] == 1:
                counter += 1
            else:
                counter = 0
            counters.append(counter)
        df['time_in_event'] = counters
    
    # Print statistics
    print(f"\n✓ Created time_in_event feature")
    print(f"\nStatistics:")
    print(f"  Max consecutive: {df['time_in_event'].max()} samples ({df['time_in_event'].max() * 10} seconds)")
    
    if (df['time_in_event'] > 0).sum() > 0:
        mean_when_positive = df[df['time_in_event'] > 0]['time_in_event'].mean()
        print(f"  Mean (when >0): {mean_when_positive:.1f} samples ({mean_when_positive * 10:.0f} seconds)")
    
    samples_in_event = (df['time_in_event'] > 0).sum()
    pct_in_event = samples_in_event / len(df) * 100
    print(f"  Samples with time_in_event > 0: {samples_in_event:,} ({pct_in_event:.2f}%)")
    
    # Show distribution
    print(f"\nDistribution of event lengths:")
    for threshold in [1, 3, 6, 12, 18, 24]:
        count = (df['time_in_event'] >= threshold).sum()
        pct = count / len(df) * 100
        seconds = threshold * 10
        print(f"  >= {threshold:2d} samples ({seconds:3d}s): {count:,} ({pct:.2f}%)")
    
    # Show some examples
    print(f"\nExample sequences (first 5 events):")
    event_starts = df[(df['time_in_event'] == 1)].head(5)
    for idx in event_starts.index:
        # Find how long this event lasts
        event_length = 1
        next_idx = idx
        while next_idx + 1 in df.index and df.loc[next_idx + 1, 'time_in_event'] > 0:
            event_length += 1
            next_idx += 1
        
        print(f"  Event at index {idx}: {event_length} samples ({event_length * 10} seconds)")
    
    return df


def handle_missing_values(df, strategy='drop_cols'):
    """Handle missing values"""
    print(f"\n=== Handling Missing Values (strategy: {strategy}) ===")
    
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


def select_features(df):
    """Select final feature set"""
    print("\n=== Feature Selection ===")
    
    required_cols = ['label']
    
    sensor_cols = [
        'down_hole_pressure',
        'slurry_flow',
        'sand_rate'
    ]
    
    engineered_cols = [
        'pressure_delta',
        'rate_delta',
        'proppant_delta',
        'time_in_event'
    ]
    
    context_cols = ['stage']
    
    feature_cols = required_cols + context_cols + sensor_cols + engineered_cols
    
    available = [col for col in feature_cols if col in df.columns]
    missing = [col for col in feature_cols if col not in df.columns]
    
    if missing:
        print(f"⚠️  Missing columns: {missing}")
    
    print(f"\n✅ Selected {len(available)} features:")
    for col in available:
        if col == 'label':
            print(f"  - {col} (target)")
        elif col == 'stage':
            print(f"  - {col} (context - heel vs toe)")
        elif col == 'time_in_event':
            print(f"  - {col} (engineered - temporal context)")
        elif 'delta' in col:
            print(f"  - {col} (engineered - change from previous)")
        else:
            print(f"  - {col} (raw sensor)")
    
    df_features = df[available].copy()
    
    print(f"\nFinal dataset shape: {df_features.shape}")
    print(f"  {len(df_features):,} samples")
    print(f"  {len(df_features.columns)} columns")
    
    return df_features


def save_features(df, output_path):
    """Save prepared features"""
    print(f"\n=== Saving Features ===")
    df.to_pickle(output_path)
    print(f"✅ Saved to: {output_path}")
    print(f"   Samples: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    print(f"   File size: {output_path.stat().st_size / (1024*1024):.1f} MB")


def main():
    output_dir = Path('data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'features.pkl'
    input_path = Path('data/combined/all_pads_combined.pkl')
    
    print("="*70)
    print("PIPI DETECTION - FEATURE PREPARATION")
    print("="*70)
    
    df = load_data(input_path)
    check_data_quality(df)
    df = create_delta_features(df)
    # df = create_time_in_event_feature(df)
    df = handle_missing_values(df, strategy='drop_cols')
    df_features = select_features(df)

    print(df_features.columns)

    save_features(df_features, output_path)
    
    print("\n" + "="*70)
    print("✅ FEATURE PREPARATION COMPLETE!")
    print("="*70)


if __name__ == '__main__':
    main()