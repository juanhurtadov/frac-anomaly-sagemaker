"""
Merge auto-labeled pressure events with raw time-series data
Binary classification: pressure event (1) vs no event (0)

Author: Juan Hurtado
Date: January 23, 2025
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import argparse


# Define project root directory
project_root = Path(__file__).absolute().parent.parent


def load_raw_data(pickle_path):
    """
    Load raw frac data from pickle file
    
    Args:
        pickle_path: Path to pickle file
        
    Returns:
        pd.DataFrame: Raw time-series data with timestamp column
    """
    print(f"Loading raw data from: {pickle_path}")
    
    # Open pickle file and load data

    for file_name in pickle_path.iterdir():
        if (str(file_name).split("\\")[-1]).endswith('pkl'):
            
            pad_df = pd.read_pickle(file_name)
            # print(pad_df.head())
    
    # Ensure timestamp column is datetime type
    pad_df['timestamp']= pad_df.index

    # sort by timestamp
    pad_df = pad_df.sort_values(by='timestamp')

    return pad_df


def load_events(events_path):
    """
    Load auto-labeled pressure events
    
    Args:
        events_path: Path to events file (CSV or pickle)
        
    Returns:
        tuple: (events DataFrame, start_column_name, end_column_name)
    """
    print(f"\nLoading events from: {events_path}")
    
    for file_name in events_path.iterdir():
        if (str(file_name).split("\\")[-1]).endswith('csv'):
            
            event_df = pd.read_csv(file_name)
            # print(event_df.head())

    return event_df


def merge_labels_binary(raw_df, events_df):
    """
    Merge event labels into raw time-series data
    All pressure events → label = 1, no event → label = 0
    
    Args:
        raw_df: DataFrame with raw time-series
        events_df: DataFrame with labeled events
        start_col: Name of event start timestamp column
        end_col: Name of event end timestamp column
        
    Returns:
        pd.DataFrame: raw_df with added 'label' column
    """
    print(f"\nMerging labels (binary)...")
    
    # Create 'label' column, initialize all to 0

    label_df = raw_df.copy()
    label_df['label'] = 0

    # Loop through each event

    for _, event in events_df.iterrows():
        # print(events_df.columns)
        start = event['event_start_time']
        end = event['event_end_time']
        well = event['well']
        pad = event['pad']

        # Create mask for timestamps in [start, end]
        mask = (label_df['timestamp'] >= start) & (label_df['timestamp'] <= end) & (label_df['well'] == well) & (label_df['pad'] == pad)

        # Set label = 1 for all rows matching the mask
        label_df.loc[mask, 'label'] = 1

    return label_df


def validate_merge(df):
    """
    Validate the merged data and print diagnostics
    
    Args:
        df: Merged DataFrame
        
    Returns:
        bool: True if validation passes
    """
    print("\n" + "="*50)
    print("MERGE VALIDATION")
    print("="*50)
    
    # TODO: Print total number of samples

    print(f"Total samples: {len(df)}")

    # TODO: Print label distribution (count and %)

    label_counts = df['label'].value_counts()
    label_percentages = df['label'].value_counts(normalize=True) * 100

    print("Label distribution:")
    for label, count in label_counts.items():
        percentage = label_percentages[label]
        print(f"  Label {label}: {count} ({percentage:.2f}%)")

    # TODO: Calculate positive class rate
    positive_rate = label_percentages.get(1, 0)
    print(f"Positive class rate: {positive_rate:.2f}%")

    # TODO: Check for missing values in critical columns

    missing_values = df.isnull().sum()
    print("Missing values per column:", missing_values)

    # TODO: Verify timestamps are sorted
    if df['timestamp'].is_monotonic_increasing:
        print("Timestamps are sorted.")


def save_merged_data(df, output_path):
    """
    Save merged data to CSV
    
    Args:
        df: Merged DataFrame
        output_path: Where to save the CSV
    """
    # TODO: Convert output_path to Path object
    output_path = Path(output_path)

    # TODO: Create parent directories if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # TODO: Save DataFrame to pickle
    df.to_pickle(output_path)

    # TODO: Calculate and print file size
    file_size = output_path.stat().st_size
    print(f"File size: {file_size} bytes")

    # TODO: Print success message with file stats
    print(f"Successfully saved merged data to {output_path}")

    


def main():
    """
    Main execution function
    """

    print(f"Project root: {project_root}")

    # Define folder paths
    raw_dir = project_root / 'data' / 'raw'
    output_dir = project_root / 'data' / 'processed'

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True,exist_ok=True)

    # Get all the pad folders in the raw directory
    pad_folders = [f.name for f in raw_dir.iterdir() if f.is_dir()]
    print(f"Found {len(pad_folders)} pad folders in the raw directory")
    print(pad_folders)

    for pad_folder in pad_folders:
        print(f"Processing pad folder: {pad_folder}")
        # Load raw data
        raw_data_df = load_raw_data(raw_dir / pad_folder)
        # print(f"Raw data: {raw_data_df}")

        # Load event data
        event_data_df = load_events(raw_dir / pad_folder)
        # print(f"Event data: {event_data_df}")

        # Merge labels (binary)
        labeled_df = merge_labels_binary(raw_data_df, event_data_df)

        # Validate merge
        validate_merge(labeled_df)

        # Save results
        save_merged_data(labeled_df, output_dir / f"{pad_folder}_labeled.pkl")  

        # break

    # Print completion message
    print("All pad folders processed successfully.")


if __name__ == '__main__':
    main()