import os
import boto3
import pytest
from moto import mock_aws
from lidar_etl import LidarETL

# --- Fixtures (Setup) ---

@pytest.fixture
def aws_credentials():
    """Mocked AWS Credentials for moto."""
    os.environ["AWS_ACCESS_KEY_ID"] = "testing"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
    os.environ["AWS_SECURITY_TOKEN"] = "testing"
    os.environ["AWS_SESSION_TOKEN"] = "testing"
    os.environ["AWS_REGION"] = "us-east-1"
    os.environ["TARGET_S3_BUCKET"] = "test-target-bucket"
    os.environ["DYNAMODB_TABLE"] = "TestMetadata"

@pytest.fixture
def s3_setup(aws_credentials):
    """Creates mock S3 buckets."""
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        # Create Source Bucket (USGS simulation)
        s3.create_bucket(Bucket="usgs-source-bucket")
        # Create Target Bucket (Our bucket)
        s3.create_bucket(Bucket="test-target-bucket")
        yield s3

@pytest.fixture
def dynamodb_setup(aws_credentials):
    """Creates mock DynamoDB table."""
    with mock_aws():
        dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
        dynamodb.create_table(
            TableName="TestMetadata",
            KeySchema=[{'AttributeName': 'lidar_id', 'KeyType': 'HASH'}],
            AttributeDefinitions=[{'AttributeName': 'lidar_id', 'AttributeType': 'S'}],
            ProvisionedThroughput={'ReadCapacityUnits': 1, 'WriteCapacityUnits': 1}
        )
        yield dynamodb

# --- Tests ---

def test_extract_download(s3_setup):
    """Test if extract_from_source downloads a file correctly."""
    
    # 1. Prepare: Upload a dummy file to the 'Source' bucket
    source_bucket = "usgs-source-bucket"
    file_key = "data/test_file.laz"
    dummy_content = b"fake binary lidar data"
    
    s3_setup.put_object(Bucket=source_bucket, Key=file_key, Body=dummy_content)
    
    # 2. Run: Initialize ETL and try to download
    etl = LidarETL()
    download_dir = "./tests/temp_downloads"
    local_path = etl.extract_from_source(source_bucket, file_key, download_dir)

    # 3. Verify: Check if file exists locally
    assert os.path.exists(local_path)
    
    # Check if content matches
    with open(local_path, "rb") as f:
        assert f.read() == dummy_content

    # Cleanup
    if os.path.exists(local_path):
        os.remove(local_path)
        os.rmdir(download_dir)

def test_load_to_aws(s3_setup, dynamodb_setup):
    """Test if load_to_aws uploads file to S3 and writes to DynamoDB."""
    
    etl = LidarETL()
    
    # 1. Prepare: Create a dummy processed file locally
    dummy_pcd_path = "test_scan.pcd"
    with open(dummy_pcd_path, "w") as f:
        f.write("dummy point cloud data")

    # Mock metadata
    metadata = {
        "original_point_count": 1000,
        "processed_point_count": 500,
        "processing_timestamp": 123456789
    }

    # 2. Run: Execute the Load step
    try:
        etl.load_to_aws(dummy_pcd_path, metadata)
    finally:
        # Cleanup local file immediately
        if os.path.exists(dummy_pcd_path):
            os.remove(dummy_pcd_path)

    # 3. Verify S3 Upload
    s3 = boto3.client("s3", region_name="us-east-1")
    response = s3.list_objects(Bucket="test-target-bucket")
    
    assert "Contents" in response
    # Expecting key: processed_lidar/test_scan.pcd
    uploaded_key = response["Contents"][0]["Key"]
    assert uploaded_key == "processed_lidar/test_scan.pcd"

    # 4. Verify DynamoDB Insert
    dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
    table = dynamodb.Table("TestMetadata")
    
    # The Partition Key is the filename
    item = table.get_item(Key={'lidar_id': 'test_scan.pcd'})
    
    assert 'Item' in item
    assert item['Item']['original_point_count'] == 1000
    assert item['Item']['s3_url'] == "s3://test-target-bucket/processed_lidar/test_scan.pcd"