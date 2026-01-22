import os
import logging
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

def bootstrap_aws():
    """
    Reads configuration from .env and creates:
    1. S3 Bucket for storing processed LiDAR data.
    2. DynamoDB Table for storing metadata.
    """
    region = os.getenv("AWS_REGION", "us-east-1")
    bucket_name = os.getenv("TARGET_S3_BUCKET")
    table_name = os.getenv("DYNAMODB_TABLE")
    
    # Validation
    if not bucket_name or not table_name:
        logger.error("❌ Configuration missing. Please ensure TARGET_S3_BUCKET and DYNAMODB_TABLE are set in your .env file.")
        return

    logger.info(f"Initializing AWS resources in region: {region}")
    
    # Initialize Boto3 clients
    s3 = boto3.client(
        's3',
        region_name=region,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )
    dynamodb = boto3.resource(
        'dynamodb',
        region_name=region,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )

    # ---------------------------------------------------------
    # 1. S3 Bucket Creation
    # ---------------------------------------------------------
    try:
        # Check if bucket exists
        s3.head_bucket(Bucket=bucket_name)
        logger.info(f"✅ S3 Bucket '{bucket_name}' already exists.")
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == '404':
            try:
                if region == 'us-east-1':
                    s3.create_bucket(Bucket=bucket_name)
                else:
                    s3.create_bucket(
                        Bucket=bucket_name,
                        CreateBucketConfiguration={'LocationConstraint': region}
                    )
                logger.info(f"✅ Successfully created S3 Bucket: {bucket_name}")
            except ClientError as create_error:
                logger.error(f"❌ Failed to create bucket: {create_error}")
        else:
            logger.error(f"❌ Error checking bucket: {e}")

    # ---------------------------------------------------------
    # 2. DynamoDB Table Creation
    # ---------------------------------------------------------
    try:
        table = dynamodb.Table(table_name)
        table.load()
        logger.info(f"✅ DynamoDB Table '{table_name}' already exists.")
    except ClientError as e:
        if e.response['Error']['Code'] == 'ResourceNotFoundException':
            try:
                logger.info(f"⏳ Creating DynamoDB Table: {table_name}...")
                table = dynamodb.create_table(
                    TableName=table_name,
                    KeySchema=[
                        {
                            'AttributeName': 'lidar_id',
                            'KeyType': 'HASH'  # Partition key
                        }
                    ],
                    AttributeDefinitions=[
                        {
                            'AttributeName': 'lidar_id',
                            'AttributeType': 'S' # String
                        }
                    ],
                    ProvisionedThroughput={
                        'ReadCapacityUnits': 5,
                        'WriteCapacityUnits': 5
                    }
                )
                
                # Wait for the table to exist
                logger.info("⏳ Waiting for table creation to complete...")
                table.wait_until_exists()
                logger.info(f"✅ Successfully created DynamoDB Table: {table_name}")
            except ClientError as create_error:
                logger.error(f"❌ Failed to create table: {create_error}")
        else:
            logger.error(f"❌ Error checking DynamoDB table: {e}")

if __name__ == "__main__":
    bootstrap_aws()