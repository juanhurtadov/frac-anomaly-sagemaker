"""
Upload training data to s3
"""

import boto3
import pandas as pd
from pathlib import Path
from src.config import config_class

# Path configuration

ROOT_DIR = Path(__file__).parent.parent

bucket = config_class.S3_BUCKET
local_file = ROOT_DIR / 'data' / 'combined' / 'all_pads_combined.csv'
s3_path = 'processed-data/all_pads_combined.csv'

# Load and check data
print("Loading data...")
df = pd.read_csv(local_file)
df = df[['down_hole_pressure', 'slurry_flow', 'sand_rate', 'stage','label']]
df.to_csv(local_file, index=False)
print(f"  Shape: {df.shape}")
print(f"  Size: {Path(local_file).stat().st_size / 1024 / 1024:.2f} MB")

# Upload
print(f"\nUploading to S3...")
s3 = boto3.client('s3')
s3.upload_file(local_file, bucket, s3_path)

print(f"✅ Upload complete!")
print(f"\nS3 URI: s3://{bucket}/{s3_path}")
print("\n✅ Ready to execute pipeline!")