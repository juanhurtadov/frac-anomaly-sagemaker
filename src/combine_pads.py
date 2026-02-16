"""
Combine selected pads into single training dataset
Author: Juan Hurtado
Date: January 23, 2025
"""

import pandas as pd
from pathlib import Path


"""
Combine selected pads into single training dataset
"""
import pandas as pd
from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'combined'

# Select pads to use
SELECTED_PADS = [
    'BSMC3WP',
    'SoniaR6WP',
    'Gourley1H-6H',
    'Geffert'
]

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Combining pads:")
    for pad in SELECTED_PADS:
        print(f"  • {pad}")
    print()
    
    # Load and combine all pads
    dfs = []
    for pad_name in SELECTED_PADS:
        file_path = PROCESSED_DIR / f'{pad_name}_labeled.pkl'
        
        if not file_path.exists():
            print(f"⚠️  Warning: {file_path.name} not found, skipping")
            continue
        
        print(f"Loading {pad_name}...")
        print('file_path:', file_path)
        df = pd.read_pickle(file_path)
        dfs.append(df)
    
    # Combine
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Sort by timestamp
    combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'])
    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
    
    # Validation
    print("\n" + "="*60)
    print("COMBINED DATASET")
    print("="*60)
    print(f"Total samples: {len(combined_df):,}")
    print(f"\nLabel distribution:")
    label_counts = combined_df['label'].value_counts()
    for label in sorted(label_counts.index):
        count = label_counts[label]
        pct = count / len(combined_df) * 100
        print(f"  Label {label}: {count:,} ({pct:.2f}%)")
    
    positive_rate = combined_df['label'].mean()
    print(f"\nPositive class rate: {positive_rate:.2%}")
    
    # Save
    output_path = OUTPUT_DIR / 'all_pads_combined.pkl'
    combined_df.to_pickle(output_path)
    
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\n✅ Saved to: {output_path}")
    print(f"   Size: {file_size_mb:.1f} MB")
    print("="*60)

if __name__ == '__main__':
    main()