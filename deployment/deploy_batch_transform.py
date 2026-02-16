"""
Batch Transform Script for PIPI Detection Model

This script processes large datasets in batch mode for:
- Post-job quality control reports
- Historical data analysis
- Bulk PIPI event classification

Use Case:
- Analyze entire well's pressure data after completion
- Generate QC reports for management
- Compare PIPI rates across multiple wells

Cost: Pay only while running (~$0.27/hr on ml.m5.large)
      Example: 1 million rows = ~30 min = ~$0.14

Author: Juan (BP Interview Demo)
"""

import boto3
import sagemaker
from sagemaker.transformer import Transformer
from sagemaker.inputs import TransformInput
from datetime import datetime
import pandas as pd
import os


def prepare_batch_input(
    input_csv_path,
    output_s3_path,
    feature_columns=None
):
    """
    Prepare input data for batch transform
    
    Args:
        input_csv_path: Local path to input CSV file
        output_s3_path: S3 path to upload prepared data
        feature_columns: List of feature column names (optional)
        
    Returns:
        s3_input_uri: S3 URI of uploaded batch input
    """
    print("="*80)
    print("PREPARING BATCH INPUT DATA")
    print("="*80)
    
    # Load data
    print(f"\n📥 Loading data from: {input_csv_path}")
    df = pd.read_csv(input_csv_path)
    print(f"   Shape: {df.shape}")
    
    # Select features if specified
    if feature_columns:
        print(f"\n🔧 Filtering to {len(feature_columns)} features")
        df = df[feature_columns]
    
    # Remove target column if present (we're predicting, not training!)
    if 'is_pipi' in df.columns:
        print(f"   ⚠️  Removing target column 'is_pipi'")
        df = df.drop('is_pipi', axis=1)
    
    # Save locally without header (SageMaker batch transform expects no header)
    local_batch_file = 'batch_input.csv'
    df.to_csv(local_batch_file, index=False, header=False)
    print(f"\n💾 Saved locally: {local_batch_file}")
    print(f"   Rows: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    
    # Upload to S3
    print(f"\n📤 Uploading to S3: {output_s3_path}")
    s3_client = boto3.client('s3')
    
    # Parse S3 path
    if output_s3_path.startswith('s3://'):
        output_s3_path = output_s3_path[5:]
    
    bucket, key = output_s3_path.split('/', 1)
    
    s3_client.upload_file(local_batch_file, bucket, key)
    
    s3_input_uri = f"s3://{bucket}/{key}"
    print(f"✅ Upload complete: {s3_input_uri}")
    
    return s3_input_uri


def run_batch_transform(
    model_name,
    input_s3_uri,
    output_s3_path,
    instance_type='ml.m5.large',
    instance_count=1,
    max_payload_mb=6,
    job_name=None
):
    """
    Run batch transform job
    
    Args:
        model_name: Name of the model (from training or Model Registry)
        input_s3_uri: S3 URI to input CSV file
        output_s3_path: S3 path for output predictions
        instance_type: Instance type for transform job
        instance_count: Number of instances
        max_payload_mb: Max payload size in MB
        job_name: Custom job name
        
    Returns:
        output_s3_uri: S3 URI where predictions are saved
    """
    print("="*80)
    print("RUNNING BATCH TRANSFORM JOB")
    print("="*80)
    
    # Generate job name if not provided
    if job_name is None:
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        job_name = f'pipi-batch-transform-{timestamp}'
    
    # Create transformer
    session = sagemaker.Session()
    
    transformer = Transformer(
        model_name=model_name,
        instance_count=instance_count,
        instance_type=instance_type,
        output_path=output_s3_path,
        accept='text/csv',
        assemble_with='Line',
        max_payload=max_payload_mb,
        sagemaker_session=session
    )
    
    # Display configuration
    print(f"\n⚙️  Transform Job Configuration:")
    print(f"   Job Name: {job_name}")
    print(f"   Model: {model_name}")
    print(f"   Input: {input_s3_uri}")
    print(f"   Output: {output_s3_path}")
    print(f"   Instance: {instance_type} x {instance_count}")
    print(f"   Cost: ~$0.27/hr (ml.m5.large)")
    
    # Start transform
    print(f"\n🚀 Starting batch transform job...")
    
    try:
        transformer.transform(
            data=input_s3_uri,
            content_type='text/csv',
            split_type='Line',
            job_name=job_name,
            wait=True,  # Wait for completion
            logs=True   # Stream logs
        )
        
        print(f"\n{'='*80}")
        print(f"✅ BATCH TRANSFORM COMPLETE!")
        print(f"{'='*80}")
        print(f"Job Name: {job_name}")
        print(f"Output Location: {output_s3_path}")
        
        # Construct output URI (SageMaker appends .out to filename)
        input_filename = input_s3_uri.split('/')[-1]
        output_filename = f"{input_filename}.out"
        output_s3_uri = f"{output_s3_path}/{output_filename}"
        
        return output_s3_uri
        
    except Exception as e:
        print(f"\n❌ Batch transform failed: {e}")
        raise


def download_and_analyze_results(
    output_s3_uri,
    original_data_path=None,
    local_output_path='batch_predictions.csv'
):
    """
    Download batch predictions and analyze results
    
    Args:
        output_s3_uri: S3 URI of prediction results
        original_data_path: Path to original data (for merging)
        local_output_path: Local path to save results
        
    Returns:
        results_df: DataFrame with predictions
    """
    print("="*80)
    print("DOWNLOADING AND ANALYZING RESULTS")
    print("="*80)
    
    # Download from S3
    print(f"\n📥 Downloading from: {output_s3_uri}")
    
    s3_client = boto3.client('s3')
    
    # Parse S3 URI
    if output_s3_uri.startswith('s3://'):
        output_s3_uri = output_s3_uri[5:]
    
    bucket, key = output_s3_uri.split('/', 1)
    
    s3_client.download_file(bucket, key, local_output_path)
    print(f"✅ Downloaded to: {local_output_path}")
    
    # Load predictions
    predictions = pd.read_csv(local_output_path, header=None, names=['prediction'])
    print(f"\n📊 Predictions shape: {predictions.shape}")
    
    # Analyze
    print(f"\n{'='*80}")
    print("BATCH PREDICTION SUMMARY")
    print(f"{'='*80}")
    
    total_samples = len(predictions)
    pipi_events = (predictions['prediction'] == 1).sum()
    normal_events = (predictions['prediction'] == 0).sum()
    pipi_rate = pipi_events / total_samples * 100
    
    print(f"Total Samples: {total_samples:,}")
    print(f"PIPI Events Detected: {pipi_events:,} ({pipi_rate:.2f}%)")
    print(f"Normal Operations: {normal_events:,} ({100-pipi_rate:.2f}%)")
    
    # Merge with original data if provided
    if original_data_path and os.path.exists(original_data_path):
        print(f"\n🔗 Merging with original data...")
        original_df = pd.read_csv(original_data_path)
        
        # Add predictions
        original_df['pipi_prediction'] = predictions['prediction'].values
        
        # Save combined results
        combined_path = 'batch_results_with_features.csv'
        original_df.to_csv(combined_path, index=False)
        print(f"✅ Combined results saved to: {combined_path}")
        
        return original_df
    
    return predictions


def create_qc_report(
    predictions_df,
    output_path='pipi_qc_report.txt',
    stage_column=None
):
    """
    Generate QC report from batch predictions
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Path to save report
        stage_column: Column name for stage numbers (if available)
    """
    print(f"\n{'='*80}")
    print("GENERATING QC REPORT")
    print(f"{'='*80}")
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("PIPI DETECTION - POST-JOB QUALITY CONTROL REPORT")
    report_lines.append("="*80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # Overall statistics
    total = len(predictions_df)
    pipi_count = (predictions_df['pipi_prediction'] == 1).sum()
    pipi_rate = pipi_count / total * 100
    
    report_lines.append("OVERALL STATISTICS:")
    report_lines.append(f"  Total Measurements: {total:,}")
    report_lines.append(f"  PIPI Events Detected: {pipi_count:,}")
    report_lines.append(f"  PIPI Rate: {pipi_rate:.2f}%")
    report_lines.append("")
    
    # Per-stage analysis if stage column available
    if stage_column and stage_column in predictions_df.columns:
        report_lines.append("PER-STAGE ANALYSIS:")
        report_lines.append("-" * 80)
        
        stage_stats = predictions_df.groupby(stage_column)['pipi_prediction'].agg([
            ('total', 'count'),
            ('pipi_events', 'sum'),
            ('pipi_rate', lambda x: x.sum() / len(x) * 100)
        ])
        
        for stage, row in stage_stats.iterrows():
            report_lines.append(f"  Stage {stage}:")
            report_lines.append(f"    Measurements: {int(row['total']):,}")
            report_lines.append(f"    PIPI Events: {int(row['pipi_events']):,}")
            report_lines.append(f"    PIPI Rate: {row['pipi_rate']:.2f}%")
            report_lines.append("")
    
    # Recommendations
    report_lines.append("RECOMMENDATIONS:")
    if pipi_rate > 5:
        report_lines.append("  ⚠️  High PIPI rate detected - Review operational parameters")
    elif pipi_rate > 2:
        report_lines.append("  ⚡ Moderate PIPI rate - Monitor future stages")
    else:
        report_lines.append("  ✅ Low PIPI rate - Operations within normal range")
    
    report_lines.append("")
    report_lines.append("="*80)
    
    # Write report
    report_text = "\n".join(report_lines)
    
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\n📄 Report saved to: {output_path}")
    
    return report_text


if __name__ == "__main__":
    """
    Example Usage:
    
    # Step 1: Prepare batch input
    input_uri = prepare_batch_input(
        input_csv_path='data/test_data.csv',
        output_s3_path='s3://juan-frac-ml-2025/batch-inference/input/test_batch.csv',
        feature_columns=['pressure_diff', 'slope', 'flow_rate', ...]
    )
    
    # Step 2: Run batch transform
    output_uri = run_batch_transform(
        model_name='pipi-detection-model',
        input_s3_uri=input_uri,
        output_s3_path='s3://juan-frac-ml-2025/batch-inference/output/'
    )
    
    # Step 3: Download and analyze results
    results = download_and_analyze_results(
        output_s3_uri=output_uri,
        original_data_path='data/test_data.csv'
    )
    
    # Step 4: Generate QC report
    create_qc_report(
        predictions_df=results,
        output_path='well_123_qc_report.txt',
        stage_column='stage_number'
    )
    """
    
    print("="*80)
    print("PIPI DETECTION - BATCH TRANSFORM PROCESSOR")
    print("="*80)
    print("\n⚠️  This script is ready to run but not executed by default")
    print("   Uncomment the code below to process batch data")
    print("\n   Estimated cost: $0.27/hr while running")
    print("   Example: 1M rows = ~30 min = ~$0.14")
    print("="*80)
    
    # Uncomment to actually run batch transform:
    """
    # Full pipeline example
    try:
        # Step 1: Prepare input
        input_uri = prepare_batch_input(
            input_csv_path='data/processed/all_pads_filtered.csv',
            output_s3_path='s3://juan-frac-ml-2025/batch-inference/input/batch_test.csv'
        )
        
        # Step 2: Run transform
        output_uri = run_batch_transform(
            model_name='pipi-detection-model-2026-02-03-17-30-00-123',  # From training
            input_s3_uri=input_uri,
            output_s3_path='s3://juan-frac-ml-2025/batch-inference/output/'
        )
        
        # Step 3: Analyze results
        results = download_and_analyze_results(
            output_s3_uri=output_uri,
            original_data_path='data/processed/all_pads_filtered.csv'
        )
        
        # Step 4: Generate report
        create_qc_report(results, stage_column='stage_number')
        
    except Exception as e:
        print(f"Error: {e}")
    """