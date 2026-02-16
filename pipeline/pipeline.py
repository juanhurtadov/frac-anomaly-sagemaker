"""

SageMaker Pipeline for PIPI Detection Model

Creates an end-to-end MLOps pipeline:
1. Preprocessing - Feature engineering and data validation
2. Training - Train RandomForest model
3. Evaluation - Check if model meets performance thresholds
4. Conditional Registration - Only register good models
5. (Optional) Endpoint Deployment - Deploy for real-time predictions

Usage:
    python pipeline.py --create    # Create pipeline
    python pipeline.py --execute   # Run pipeline
    python pipeline.py --both      # Create and run
"""
import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TrainingInput
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo, ConditionEquals
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterString, ParameterFloat, ParameterInteger, ParameterBoolean
from sagemaker.workflow.properties import PropertyFile
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
import os
from pathlib import Path
import sys
from datetime import datetime
import argparse
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from src.config import config_class


# First function will get the sagemaker_session
def get_sagemaker_session():

    """
    Initialize SageMaker session
    
    TODO:
    - Create boto3 session
    - Create SageMaker session
    - Get execution role
    - Get default S3 bucket
    - Get region
    
    Returns:
        dict with session, role, bucket, region
    """

    # create boto3 session (AWS SKD to interact with AWS services) and sagemaker session
    boto_session = boto3.Session()
    region = boto_session.region_name
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    # bucket
    bucket = config_class.S3_BUCKET

    role = getattr(config_class, "SAGEMAKER_ROLE", None)
    if not role or ":role/" not in role:
        raise ValueError(
            f"config_class.SAGEMAKER_ROLE must be a role ARN (arn:aws:iam::...:role/...). Got: {role}"
        )

    return {
        "boto_session": boto_session,
        "sagemaker_session": sagemaker_session,
        "role": role,
        "bucket": bucket,
        "region": region,
    }

def create_pipeline_parameters(bucket):
    """
    Define pipeline parameters (user-configurable inputs)
    
    These allow users to override values when executing pipeline.
    
    TODO:
    - Input data path
    - Processing instance type/count
    - Training instance type/count
    - Hyperparameters (n_estimators, max_depth, etc.)
    - Deployment flag (deploy endpoint or not)
    
    Args:
        bucket: S3 bucket name
        
    Returns:
        dict of ParameterString/Integer/Float/Boolean objects
    """
    
    # input data path
    input_data = ParameterString(name="InputDataPath",
                                 default_value = f"s3://{bucket}/processed-data/all_pads_combined.csv")
    
    # processing instance type
    processing_instance = ParameterString(name='ProcessingInstanceType',
                                         default_value=config_class.PROCESESSING_INSTANCE)    

    # processing instance count
    processsing_instance_count = ParameterInteger(name='ProcessingInstanceCount',
                                                  default_value=1)
    
    # Training parameters
    training_instance = ParameterString(name='TrainingInstanceType',
                                        default_value=config_class.TRAINING_INSTANCE)

    # training instance count 
    training_instance_count = ParameterInteger(name='TrainingInstanceCount',
                                               default_value=1)
    
    # Model hyperparameters
    n_estimators = ParameterInteger(name='NEstimators',
                                   default_value=config_class.MODEL_PARAMS['n_estimators'])
    max_depth = ParameterInteger(name='MaxDepth',
                                default_value=config_class.MODEL_PARAMS['max_depth'])
    min_samples_split = ParameterInteger(name='MinSamplesSplit',
                                        default_value=config_class.MODEL_PARAMS['min_samples_split'])
    min_samples_leaf = ParameterInteger(name='MinSamplesLeaf',
                                       default_value=config_class.MODEL_PARAMS['min_samples_leaf'])
    class_weight = ParameterString(name='ClassWeight',
                                  default_value=config_class.MODEL_PARAMS['class_weight'])
    random_state = ParameterInteger(name='RandomState',
                                   default_value=config_class.MODEL_PARAMS['random_state']) 
    n_jobs = ParameterInteger(name='NJobs',
                             default_value=config_class.MODEL_PARAMS['n_jobs'])

    # Deployment flag (dont deploy by default (use batch transform))
    deploy_model = ParameterBoolean(name='DeployModel',
                                   default_value=False)

    parameters_dict = {
        "input_data": input_data,
        "processing_instance": processing_instance,
        "processsing_instance_count": processsing_instance_count,
        "training_instance": training_instance,
        "training_instance_count": training_instance_count,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": class_weight,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "deploy_model": deploy_model
    }

    # retrun all parameters as a dict
    return parameters_dict

def create_preprocessing_step(
    session,
    role,
    bucket,
    processing_instance_type,
    processing_instance_count,
    input_data
):
    sklearn_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type=processing_instance_type,
        instance_count=processing_instance_count,
        sagemaker_session=session,
    )

    # Tip: avoid dynamic S3 prefixes for Pipelines (makes runs harder to track).
    # But if you want versioning, keep it.
    version = datetime.now().strftime("%Y%m%d%H%M%S")
    output_prefix = f"s3://{bucket}/processed/{version}"

    preprocessing_step = ProcessingStep(
        name="PreprocessingStep",
        processor=sklearn_processor,
        code="src/preprocessing.py",
        inputs=[
            ProcessingInput(
                input_name="raw",
                source=input_data,                       # S3 URI (or parameter)
                destination="/opt/ml/processing/input"    # container path
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="train",
                source="/opt/ml/processing/output/train",
                destination=f"{output_prefix}/train/"
            ),
            ProcessingOutput(
                output_name="validation",
                source="/opt/ml/processing/output/val",
                destination=f"{output_prefix}/val/"
            ),
            ProcessingOutput(
                output_name="test",
                source="/opt/ml/processing/output/test",
                destination=f"{output_prefix}/test/"
            ),
        ])

    return preprocessing_step

def create_training_step(
    session,
    role,
    bucket,
    training_instance_type,
    training_instance_count,
    hyperparameters,
    preprocessing_step
):
    """
    Create training step
    
    This step:
    - Runs train.py
    - Trains RandomForest model
    - Saves model.joblib and metrics.json
    
    TODO:
    - Create SKLearn estimator
    - Define hyperparameters
    - Define training inputs (from preprocessing step outputs)
    - Create TrainingStep
    
    Args:
        session: SageMaker session
        role: Execution role ARN
        bucket: S3 bucket
        training_instance_type: Instance type parameter
        training_instance_count: Instance count parameter
        hyperparameters: Dict of hyperparameters
        preprocessing_step: Previous step (to get outputs)
        
    Returns:
        TrainingStep object
    """

    # create estimator
    sklearn_estimator = SKLearn(entry_point="train.py",
                                source_dir= "src",
                                framework_version="1.2-1",
                                role=role,
                                instance_type=training_instance_type,
                                instance_count=training_instance_count,
                                base_job_name="pipi-detection-train",
                                sagemaker_session=session,
                                hyperparameters=hyperparameters)

    # create training step
    training_step = TrainingStep(
        name="TrainingStep",
        estimator=sklearn_estimator,
        inputs={
            "train": TrainingInput(
                s3_data=preprocessing_step.properties.ProcessingOutputConfig.Outputs['train'].S3Output.S3Uri,
                content_type="text/csv"
            ),
            "validation": TrainingInput(
                s3_data=preprocessing_step.properties.ProcessingOutputConfig.Outputs['validation'].S3Output.S3Uri,
                content_type="text/csv"
            )

        }
    )

    return training_step

def create_evaluation_step(
    session,
    bucket,
    role,
    processing_instance_type,
    processing_instance_count,
    training_step,
    preprocessing_step
):
    """Create evaluation step"""
    
    print(f"\n{'='*70}")
    print("CREATING EVALUATION STEP")
    print(f"{'='*70}")
    
    # Create processor
    sklearn_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type=processing_instance_type,
        instance_count=processing_instance_count,
        base_job_name="pipi-detection-eval",
        sagemaker_session=session,
    )
    
    # Create PropertyFile
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json"
    )
    
    print(f"  PropertyFile created: {evaluation_report.name}")
    
    # Create evaluation step
    evaluation_step = ProcessingStep(
        name="EvaluationStep",
        processor=sklearn_processor,
        code="src/evaluate.py",  # ← FIXED!
        
        inputs=[
            ProcessingInput(
                source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/input/model",
                input_name="model"
            ),
            ProcessingInput(
                source=preprocessing_step.properties.ProcessingOutputConfig.Outputs['test'].S3Output.S3Uri,
                destination="/opt/ml/processing/input/test",
                input_name="test-data"
            )
        ],
        
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/output",
                destination=f"s3://{bucket}/evaluation/{datetime.now().strftime('%Y%m%d')}"
            )
        ],
        
        property_files=[evaluation_report]
    )
    
    print(f"  Evaluation step created: {evaluation_step.name}")
    print(f"  Code path: {(PROJECT_ROOT / 'src' / 'evaluate.py').as_posix()}")
    print(f"✅ Evaluation step complete")
    
    return evaluation_step, evaluation_report

def create_conditional_registration_step(
    role,
    training_step,
    evaluation_step,
    evaluation_report,
    model_package_group_name="pipi-detection-model-group"
):
    """
    Create conditional model registration
    
    This step:
    - Checks if evaluation.json says "APPROVE"
    - If yes: Register model in Model Registry
    - If no: Stop pipeline (model not good enough)
    
    TODO:
    - Create condition (check recall >= threshold)
    - Create RegisterModel step
    - Create ConditionStep (if/else logic)
    
    Args:
        role: Execution role ARN
        training_step: Training step (to get model)
        evaluation_report: PropertyFile from evaluation step
        model_package_group_name: Model registry group name
        
    Returns:
        ConditionStep object
    """

    # 1) Conditions (make sure these json_paths match your evaluation.json structure!)
    condition_status = ConditionEquals(
        left=JsonGet(
            step_name=evaluation_step.name,
            property_file=evaluation_report,   # pass the PropertyFile object
            json_path="decision",
        ),
        right="APPROVE",
    )

    condition_recall = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=evaluation_step.name,
            property_file=evaluation_report,
            json_path="test_recall",
        ),
        right=config_class.MIN_RECALL,
    )

    # 2) Model metrics (point to the evaluation output in S3)
    evaluation_s3_uri = evaluation_step.properties.ProcessingOutputConfig.Outputs[
    "evaluation"
    ].S3Output.S3Uri

    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=evaluation_s3_uri,
            content_type="application/json",
        )
)
    # 3) Register model
    register_model_step = RegisterModel(
        name="RegisterModelStep",
        estimator=training_step.estimator,
        model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.t2.medium", "ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=model_package_group_name,
        model_metrics=model_metrics,
        approval_status="PendingManualApproval",
    )

    # 4) Conditional step
    conditional_step = ConditionStep(
        name="ConditionalModelRegistrationStep",
        conditions=[condition_status, condition_recall],
        if_steps=[register_model_step],
        else_steps=[],
    )

    return conditional_step

def create_pipeline(
    pipeline_name="pipi-detection-pipeline",
    pipeline_description="End-to-end MLOps pipeline for PIPI detection"
):
    """
    Create complete SageMaker Pipeline
    
    This function:
    - Initializes AWS session
    - Creates all parameters
    - Creates all steps
    - Assembles pipeline
    
    TODO:
    - Call all helper functions above
    - Assemble steps in correct order
    - Create Pipeline object
    
    Returns:
        Pipeline object
    """

    session_parameters = get_sagemaker_session()
    
    print(session_parameters)

    parameters = create_pipeline_parameters(session_parameters['bucket'])
    print(parameters)
    
    preprocessing_step = create_preprocessing_step(
        session=session_parameters['sagemaker_session'],
        role=session_parameters['role'],
        bucket=session_parameters['bucket'],
        processing_instance_type=parameters['processing_instance'].default_value,
        processing_instance_count=parameters['processsing_instance_count'].default_value,
        input_data=parameters['input_data'].default_value)
    
    print(preprocessing_step)

    training_step = create_training_step(
        session=session_parameters['sagemaker_session'],
        role=session_parameters['role'],
        bucket=session_parameters['bucket'],
        training_instance_count=parameters['training_instance_count'].default_value,
        training_instance_type=parameters['training_instance'].default_value,
        hyperparameters={
            "n_estimators": parameters['n_estimators'].default_value,
            "max_depth": parameters['max_depth'].default_value,
            "min_samples_split": parameters['min_samples_split'].default_value,
            "min_samples_leaf": parameters['min_samples_leaf'].default_value,
            "class_weight": parameters['class_weight'].default_value,
            "random_state": parameters['random_state'].default_value,
            "n_jobs": parameters['n_jobs'].default_value,
        },preprocessing_step=preprocessing_step
    )

    print(training_step)

    evaluation_step, evaluation_report = create_evaluation_step(
        session=session_parameters['sagemaker_session'],
        role=session_parameters['role'],
        bucket=session_parameters['bucket'],
        processing_instance_type=parameters['processing_instance'].default_value,
        processing_instance_count=parameters['processsing_instance_count'].default_value,
        training_step=training_step,
        preprocessing_step=preprocessing_step
    )

    print(evaluation_step)

    conditional_step = create_conditional_registration_step(
        role=session_parameters['role'],
        training_step=training_step,
        evaluation_step=evaluation_step,
        evaluation_report=evaluation_report,
        model_package_group_name="pipi-detection-model-group-test"
    )
    print(conditional_step)

    # create pipeline
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=parameters,
        steps=[
            preprocessing_step,
            training_step,
            evaluation_step,
            conditional_step
        ],
        sagemaker_session=session_parameters['sagemaker_session'],
    )

    print(f"\n✅ Pipeline created: {pipeline_name}")
    print(f"   Steps: {len(pipeline.steps)}")
    print(f"   Parameters: {len(pipeline.parameters)}")
    
    # TODO: Return pipeline
    return pipeline     



# if __name__ == '__main__':
#     """
#     Test pipeline components incrementally
    
#     Edit the flags below to test different functions:
#     """
    
#     parser = argparse(description="Create and/or execute SageMaker Pipeline")
#     parser.add.argument('--create', action='store_true', help='Create the pipeline')
#     parser.add.argument('--execute', action='store_true', help='Execute the pipeline')
#     parser.add.argument('--both', action='store_true', help='Create and execute the pipeline')
#     args = parser.parse_args()

#     # default to --both if nor args
#     if not (args.create or args.execute or args.both):
#         args.both = True

#     pipeline = None

#     # create pipeline
#     if args.create or args.both:
#         print("Creating pipeline...")

#         pipeline = create_pipeline()

#         # Upsert (create or update) pipeline in SageMaker
#         response = pipeline.upsert(role_arn=get_sagemaker_session()['role'])


#     if args.execute or args.both:
#         print('executing pipeline...')

#         if pipeline is None:
#             pipeline = create_pipeline()
        
#         execution = pipeline.start()
#         print(f"Pipeline execution started: {execution.arn}")
#         print("Monitor execution in SageMaker Studio or Console.")
#         # print(f"https://console.aws.amazon.com/sagemaker/home?region={region}#/pipelines/{pipeline.name}/executions/{execution.arn}")

if __name__ == '__main__':
    """
    SageMaker Pipeline Management
    
    Phase 1: Create pipeline (FREE)
    Phase 2: Execute pipeline (COSTS ~$0.12 with test data)
    
    Usage:
        python pipeline.py --create          # Safe: Just create definition
        python pipeline.py --execute         # Costs money: Run pipeline
        python pipeline.py --both            # Create + Execute (costs money)
    """
    
    parser = argparse.ArgumentParser(description="Create and/or execute SageMaker Pipeline")
    parser.add_argument('--create', action='store_true', help='Create/update pipeline definition (FREE)')
    parser.add_argument('--execute', action='store_true', help='Execute pipeline (COSTS ~$0.12)')
    parser.add_argument('--both', action='store_true', help='Create and execute pipeline (COSTS ~$0.12)')
    parser.add_argument('--yes', action='store_true', help='Skip confirmation prompts')
    args = parser.parse_args()

    # Default to --create only (safest option)
    if not (args.create or args.execute or args.both):
        print("\n⚠️  No action specified. Defaulting to --create (safe, free)")
        args.create = True

    pipeline = None
    session_config = None

    # ==========================================
    # PHASE 1: CREATE PIPELINE (FREE)
    # ==========================================
    if args.create or args.both:
        print("\n" + "="*70)
        print("PHASE 1: CREATING PIPELINE DEFINITION")
        print("="*70)
        print("\n💰 Cost: $0.00 (just creates JSON definition)")
        print("✅ Safe: No compute resources used")
        
        try:
            # Create pipeline
            print("\n[1] Building pipeline...")
            pipeline = create_pipeline()
            
            # Get session for role
            session_config = get_sagemaker_session()
            
            # Upsert (create or update) pipeline in SageMaker
            print("\n[2] Uploading to SageMaker...")
            response = pipeline.upsert(role_arn=session_config['role'])
            
            print("\n" + "="*70)
            print("✅ PIPELINE CREATED SUCCESSFULLY!")
            print("="*70)
            print(f"\nPipeline ARN: {response['PipelineArn']}")
            print(f"\nView in AWS Console:")
            print(f"https://console.aws.amazon.com/sagemaker/home?region={session_config['region']}#/pipelines/{pipeline.name}")
            
            print("\n📋 Pipeline Steps:")
            for i, step in enumerate(pipeline.steps, 1):
                print(f"  {i}. {step.name}")
            
            print("\n💡 Next Steps:")
            print("  1. Review pipeline in AWS Console")
            print("  2. Prepare test data (scripts/prepare_test_data.py)")
            print("  3. Execute with: python pipeline.py --execute")
            
        except Exception as e:
            print("\n" + "="*70)
            print("❌ PIPELINE CREATION FAILED")
            print("="*70)
            print(f"Error: {str(e)}")
            
            import traceback
            print("\nFull traceback:")
            print(traceback.format_exc())
            
            sys.exit(1)

    # ==========================================
    # PHASE 2: EXECUTE PIPELINE (COSTS MONEY)
    # ==========================================
    if args.execute or args.both:
        print("\n" + "="*70)
        print("PHASE 2: EXECUTING PIPELINE")
        print("="*70)
        
        # Safety warning
        print("\n⚠️  WARNING: This will incur AWS charges!")
        print("💰 Estimated cost: ~$0.12 (with small test data)")
        print("💰 Estimated cost: ~$0.50 (with full dataset)")
        print("⏱️  Estimated time: 30-45 minutes")
        
        # Confirm unless --yes flag
        if not args.yes:
            confirm = input("\nProceed with execution? (yes/no): ").strip().lower()
            if confirm not in ['yes', 'y']:
                print("\n❌ Execution cancelled")
                sys.exit(0)
        
        try:
            # Create pipeline if not already created
            if pipeline is None:
                print("\n[1] Loading pipeline...")
                pipeline = create_pipeline()
            
            # Get session if not already loaded
            if session_config is None:
                session_config = get_sagemaker_session()
            
            # Start execution
            print("\n[2] Starting pipeline execution...")
            execution = pipeline.start()
            
            print("\n" + "="*70)
            print("✅ PIPELINE EXECUTION STARTED!")
            print("="*70)
            print(f"\nExecution ARN: {execution.arn}")
            
            print("\n📊 Monitor Execution:")
            print(f"AWS Console:")
            print(f"https://console.aws.amazon.com/sagemaker/home?region={session_config['region']}#/pipelines/{pipeline.name}/executions/{execution.arn}")
            
            print(f"\nCloudWatch Logs:")
            print(f"https://console.aws.amazon.com/cloudwatch/home?region={session_config['region']}#logsV2:log-groups")
            
            print("\n⏱️  Pipeline Status:")
            print("  - Check AWS Console for real-time updates")
            print("  - Typical runtime: 30-45 minutes")
            print("  - You can close this terminal safely")
            
            print("\n🛑 To Stop Execution:")
            print(f"  aws sagemaker stop-pipeline-execution --pipeline-execution-arn {execution.arn}")
            
            print("\n💡 Next Steps:")
            print("  1. Monitor execution in AWS Console (link above)")
            print("  2. Check CloudWatch logs if any step fails")
            print("  3. Review model metrics in evaluation output")
            print("  4. Check Model Registry if model was approved")
            
        except Exception as e:
            print("\n" + "="*70)
            print("❌ PIPELINE EXECUTION FAILED")
            print("="*70)
            print(f"Error: {str(e)}")
            
            import traceback
            print("\nFull traceback:")
            print(traceback.format_exc())
            
            print("\n💡 Troubleshooting:")
            print("  1. Check if pipeline was created: python pipeline.py --create")
            print("  2. Verify input data exists in S3")
            print("  3. Check CloudWatch logs for detailed errors")
            
            sys.exit(1)
    
    print("\n" + "="*70)
    print("✅ COMPLETE")
    print("="*70)