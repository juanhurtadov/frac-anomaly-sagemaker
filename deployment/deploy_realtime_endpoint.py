"""
Real-Time Endpoint Deployment Script for PIPI Detection Model

This script deploys the trained RandomForest model as a real-time SageMaker endpoint
for live PIPI event detection during hydraulic fracturing operations.

Use Case:
- Live monitoring during frac operations
- Immediate alerts for PIPI events
- Real-time pump rate adjustments

Cost: ~$0.065/hr (ml.t2.medium) = ~$47/month if running 24/7
      Or ~$13/month if running only during operations (10hrs/day, 20 days/month)

Author: Juan (BP Interview Demo)
"""

import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.sklearn import SKLearnModel
from datetime import datetime
import json


def get_latest_model_from_registry(model_package_group_name='pipi-detection-model'):
    """
    Get the latest approved model from SageMaker Model Registry
    
    Args:
        model_package_group_name: Name of the model package group
        
    Returns:
        model_package_arn: ARN of the latest approved model
    """
    sm_client = boto3.client('sagemaker')
    
    # List model packages
    response = sm_client.list_model_packages(
        ModelPackageGroupName=model_package_group_name,
        ModelApprovalStatus='Approved',
        SortBy='CreationTime',
        SortOrder='Descending',
        MaxResults=1
    )
    
    if not response['ModelPackageSummaryList']:
        raise ValueError(f"No approved models found in {model_package_group_name}")
    
    model_package_arn = response['ModelPackageSummaryList'][0]['ModelPackageArn']
    
    print(f"✅ Found approved model: {model_package_arn}")
    return model_package_arn


def deploy_realtime_endpoint(
    model_data_uri=None,
    model_package_arn=None,
    endpoint_name=None,
    instance_type='ml.t2.medium',
    instance_count=1,
    role_arn='arn:aws:iam::313809440919:role/juan-ml'
):
    """
    Deploy model as real-time SageMaker endpoint
    
    Args:
        model_data_uri: S3 URI to model.tar.gz (if not using Model Registry)
        model_package_arn: ARN from Model Registry (preferred method)
        endpoint_name: Custom endpoint name (auto-generated if None)
        instance_type: EC2 instance type for hosting
        instance_count: Number of instances
        role_arn: IAM role for SageMaker
        
    Returns:
        endpoint_name: Name of the deployed endpoint
    """
    
    print("="*80)
    print("DEPLOYING REAL-TIME PIPI DETECTION ENDPOINT")
    print("="*80)
    
    # Generate endpoint name if not provided
    if endpoint_name is None:
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        endpoint_name = f'pipi-detection-{timestamp}'
    
    # Session
    session = sagemaker.Session()
    
    # Option 1: Deploy from Model Registry (recommended)
    if model_package_arn:
        print(f"\n📦 Deploying from Model Registry")
        print(f"   Model: {model_package_arn}")
        
        # Create model from registry
        model = sagemaker.ModelPackage(
            role=role_arn,
            model_package_arn=model_package_arn,
            sagemaker_session=session
        )
    
    # Option 2: Deploy from S3 model artifact
    elif model_data_uri:
        print(f"\n📦 Deploying from S3 Model Artifact")
        print(f"   Model: {model_data_uri}")
        
        # SKLearn container image
        image_uri = '683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3'
        
        model = Model(
            image_uri=image_uri,
            model_data=model_data_uri,
            role=role_arn,
            sagemaker_session=session
        )
    
    else:
        raise ValueError("Must provide either model_data_uri or model_package_arn")
    
    # Display deployment config
    print(f"\n⚙️  Deployment Configuration:")
    print(f"   Endpoint Name: {endpoint_name}")
    print(f"   Instance Type: {instance_type}")
    print(f"   Instance Count: {instance_count}")
    print(f"   Cost per Hour: ~$0.065")
    print(f"   Cost per Month (24/7): ~$47")
    print(f"   Cost per Month (10hrs/day): ~$13")
    
    # Deploy
    print(f"\n🚀 Deploying endpoint...")
    print(f"   ⏱️  This will take 5-8 minutes...")
    
    try:
        predictor = model.deploy(
            initial_instance_count=instance_count,
            instance_type=instance_type,
            endpoint_name=endpoint_name
        )
        
        print(f"\n{'='*80}")
        print(f"✅ ENDPOINT DEPLOYED SUCCESSFULLY!")
        print(f"{'='*80}")
        print(f"Endpoint Name: {endpoint_name}")
        print(f"Status: InService")
        print(f"Instance: {instance_type}")
        
        # Save endpoint info
        endpoint_info = {
            "endpoint_name": endpoint_name,
            "instance_type": instance_type,
            "instance_count": instance_count,
            "deployed_at": datetime.now().isoformat(),
            "model_source": model_package_arn or model_data_uri,
            "status": "InService"
        }
        
        with open('endpoint_info.json', 'w') as f:
            json.dump(endpoint_info, f, indent=2)
        
        print(f"\n📄 Endpoint info saved to: endpoint_info.json")
        
        return endpoint_name
    
    except Exception as e:
        print(f"\n❌ Deployment failed: {e}")
        raise


def test_endpoint(endpoint_name, test_data=None):
    """
    Test the deployed endpoint with sample data
    
    Args:
        endpoint_name: Name of the endpoint to test
        test_data: Sample input data (numpy array or pandas DataFrame)
    """
    from sagemaker.predictor import Predictor
    from sagemaker.serializers import CSVSerializer
    from sagemaker.deserializers import JSONDeserializer
    import numpy as np
    
    print(f"\n{'='*80}")
    print("TESTING ENDPOINT")
    print(f"{'='*80}")
    
    # Create predictor
    predictor = Predictor(
        endpoint_name=endpoint_name,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer()
    )
    
    # Create sample data if not provided (7 features)
    if test_data is None:
        test_data = np.array([[
            150.5,  # pressure_diff_rolling_mean
            2.3,    # pressure_slope
            45.0,   # flow_rate
            120.0,  # sand_concentration
            0.8,    # valve_position_change
            300.0,  # duration_seconds
            15.2    # pressure_variance
        ]])
    
    print(f"\n📥 Input data shape: {test_data.shape}")
    print(f"   Sample: {test_data[0][:3]}... (first 3 features)")
    
    # Make prediction
    print(f"\n🔮 Making prediction...")
    result = predictor.predict(test_data)
    
    prediction = result[0] if isinstance(result, list) else result
    
    print(f"\n{'='*80}")
    print(f"PREDICTION RESULT")
    print(f"{'='*80}")
    print(f"Input: {test_data.shape[0]} samples")
    print(f"Output: {'PIPI Event Detected! 🚨' if prediction == 1 else 'Normal Operation ✅'}")
    print(f"Raw prediction: {prediction}")
    
    return result


def delete_endpoint(endpoint_name):
    """
    Delete the endpoint to stop incurring costs
    
    Args:
        endpoint_name: Name of the endpoint to delete
    """
    sm_client = boto3.client('sagemaker')
    
    print(f"\n🗑️  Deleting endpoint: {endpoint_name}")
    
    try:
        sm_client.delete_endpoint(EndpointName=endpoint_name)
        print(f"✅ Endpoint deleted successfully")
        print(f"   💰 You will no longer be charged for this endpoint")
    except Exception as e:
        print(f"❌ Failed to delete endpoint: {e}")


def list_endpoints():
    """List all active endpoints"""
    sm_client = boto3.client('sagemaker')
    
    response = sm_client.list_endpoints(
        SortBy='CreationTime',
        SortOrder='Descending',
        MaxResults=10,
        StatusEquals='InService'
    )
    
    print(f"\n{'='*80}")
    print("ACTIVE ENDPOINTS")
    print(f"{'='*80}")
    
    if not response['Endpoints']:
        print("No active endpoints found")
        return []
    
    for ep in response['Endpoints']:
        print(f"\n📍 {ep['EndpointName']}")
        print(f"   Status: {ep['EndpointStatus']}")
        print(f"   Created: {ep['CreationTime']}")
    
    return [ep['EndpointName'] for ep in response['Endpoints']]


if __name__ == "__main__":
    """
    Example usage:
    
    # Deploy from Model Registry (recommended)
    endpoint = deploy_realtime_endpoint(
        model_package_arn='arn:aws:sagemaker:...:model-package/pipi-detection-model/1'
    )
    
    # OR deploy from S3 model artifact
    endpoint = deploy_realtime_endpoint(
        model_data_uri='s3://bucket/path/to/model.tar.gz'
    )
    
    # Test endpoint
    test_endpoint(endpoint)
    
    # When done, delete to stop costs
    delete_endpoint(endpoint)
    """
    
    print("="*80)
    print("PIPI DETECTION - REAL-TIME ENDPOINT DEPLOYMENT")
    print("="*80)
    print("\n⚠️  This script is ready to deploy but not executed by default")
    print("   Uncomment the code below to actually deploy an endpoint")
    print("\n   Estimated cost: $0.065/hr while running")
    print("   Remember to DELETE the endpoint when done to stop charges!")
    print("="*80)
    
    # Uncomment to actually deploy:
    """
    # Option 1: Deploy from Model Registry
    try:
        model_arn = get_latest_model_from_registry('pipi-detection-model')
        endpoint_name = deploy_realtime_endpoint(model_package_arn=model_arn)
        test_endpoint(endpoint_name)
    except Exception as e:
        print(f"Error: {e}")
    
    # Option 2: Deploy from specific S3 model
    # endpoint_name = deploy_realtime_endpoint(
    #     model_data_uri='s3://sagemaker-us-east-1-313809440919/pipelines-.../model.tar.gz'
    # )
    
    # List all endpoints
    # list_endpoints()
    
    # Delete when done (IMPORTANT!)
    # delete_endpoint(endpoint_name)
    """