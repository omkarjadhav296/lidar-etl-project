import os
import logging
import time
import json
from decimal import Decimal
from pathlib import Path

import boto3
import laspy
import numpy as np
import open3d as o3d
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from tqdm import tqdm

# 1. Setup Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/etl_process.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 2. Load Environment Variables
load_dotenv()

class LidarETL:
    def __init__(self):
        """Initialize AWS Clients and Config"""
        self.aws_region = os.getenv("AWS_REGION", "us-east-1")
        self.target_bucket = os.getenv("TARGET_S3_BUCKET")
        self.dynamo_table_name = os.getenv("DYNAMODB_TABLE")
        
        # Validation
        if not self.target_bucket or not self.dynamo_table_name:
            raise ValueError("Missing TARGET_S3_BUCKET or DYNAMODB_TABLE in .env file")

        # Initialize Clients
        self.s3_client = boto3.client(
            's3',
            region_name=self.aws_region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        )
        self.dynamodb = boto3.resource(
            'dynamodb',
            region_name=self.aws_region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        )

    def extract_from_source(self, source_bucket: str, object_key: str, local_dir: str = "./downloads") -> str:
        """
        Step 1: Download .laz file from Source S3 (USGS).
        """
        try:
            os.makedirs(local_dir, exist_ok=True)
            filename = os.path.basename(object_key)
            local_path = os.path.join(local_dir, filename)

            # Check if file exists to save bandwidth
            if os.path.exists(local_path):
                logger.info(f"📂 File {filename} already exists locally. Skipping download.")
                return local_path

            logger.info(f"⬇️ Starting download: s3://{source_bucket}/{object_key}")
            
            # Get object size for progress bar
            meta_data = self.s3_client.head_object(Bucket=source_bucket, Key=object_key, RequestPayer='requester')
            total_size = int(meta_data.get('ContentLength', 0))

            # Download with progress bar
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                self.s3_client.download_file(
                    Bucket=source_bucket,
                    Key=object_key,
                    Filename=local_path,
                    ExtraArgs={'RequestPayer': 'requester'}, # Crucial for USGS Public Data
                    Callback=lambda bytes_transferred: pbar.update(bytes_transferred)
                )
            
            logger.info("✅ Download completed.")
            return local_path

        except ClientError as e:
            logger.error(f"❌ AWS ClientError during Extract: {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Unexpected error during Extract: {e}")
            raise

    def transform_data(self, file_path: str, voxel_size: float = 0.5) -> tuple:
        """
        Step 2: Read .laz, convert to PointCloud, Downsample, and Extract Metadata.
        """
        try:
            logger.info(f"⚙️  Starting transformation for {file_path}")
            
            # A. Read LiDAR data using Laspy
            with laspy.open(file_path) as fh:
                las = fh.read()
                
                # Extract CRS (Coordinate Reference System)
                crs_info = "Unknown"
                if hasattr(las.header, 'parse_crs'):
                    try:
                        crs_info = str(las.header.parse_crs())
                    except:
                        pass
                
                # Stack coordinates (X, Y, Z)
                points = np.vstack((las.x, las.y, las.z)).transpose()
                original_count = len(points)
                logger.info(f"   Original Points: {original_count}")

            # B. Convert to Open3D PointCloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)

            # C. Downsample (Voxel Grid Filter)
            # This reduces file size significantly for web viewing
            logger.info(f"   Downsampling with voxel size: {voxel_size}")
            downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
            processed_count = len(downsampled_pcd.points)
            logger.info(f"   Processed Points: {processed_count}")

            # D. Calculate Bounding Box
            bbox = downsampled_pcd.get_axis_aligned_bounding_box()
            min_bound = bbox.get_min_bound()
            max_bound = bbox.get_max_bound()

            # E. Save as .pcd (Point Cloud Data)
            processed_path = file_path.replace('.laz', '.pcd').replace('.las', '.pcd')
            o3d.io.write_point_cloud(processed_path, downsampled_pcd)
            logger.info(f"✅ Transformed file saved to {processed_path}")

            # F. Prepare Metadata (Using Decimal for DynamoDB compatibility)
            metadata = {
                "file_name": os.path.basename(processed_path),
                "original_point_count": original_count,
                "processed_point_count": processed_count,
                "crs": crs_info[:100], # Truncate if too long
                "voxel_size": Decimal(str(voxel_size)),
                "bounding_box": {
                    "min_x": Decimal(str(min_bound[0])),
                    "min_y": Decimal(str(min_bound[1])),
                    "min_z": Decimal(str(min_bound[2])),
                    "max_x": Decimal(str(max_bound[0])),
                    "max_y": Decimal(str(max_bound[1])),
                    "max_z": Decimal(str(max_bound[2]))
                },
                "processing_timestamp": Decimal(str(time.time()))
            }
            
            return metadata, processed_path

        except Exception as e:
            logger.error(f"❌ Error during Transformation: {e}")
            raise

    def load_to_aws(self, local_pcd_path: str, metadata: dict):
        """
        Step 3: Upload .pcd to S3 and Metadata to DynamoDB.
        """
        try:
            file_name = os.path.basename(local_pcd_path)
            s3_key = f"processed_lidar/{file_name}"

            # A. Upload to S3
            logger.info(f"⬆️  Uploading {file_name} to bucket {self.target_bucket}")
            self.s3_client.upload_file(local_pcd_path, self.target_bucket, s3_key)
            
            # Construct S3 URL
            s3_url = f"s3://{self.target_bucket}/{s3_key}"
            metadata['s3_url'] = s3_url

            # B. Insert into DynamoDB
            logger.info(f"📝 Inserting metadata into DynamoDB table {self.dynamo_table_name}")
            table = self.dynamodb.Table(self.dynamo_table_name)
            
            # 'lidar_id' is our Partition Key
            item = {
                'lidar_id': file_name, 
                **metadata
            }
            
            table.put_item(Item=item)
            logger.info("✅ Load phase completed successfully.")

        except ClientError as e:
            logger.error(f"❌ AWS ClientError during Load: {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Unexpected error during Load: {e}")
            raise

    def run_pipeline(self, source_bucket, source_key):
        """
        Orchestrates the ETL Process.
        """
        logger.info("=== 🚀 Starting ETL Pipeline ===")
        try:
            # 1. Extract
            local_laz = self.extract_from_source(source_bucket, source_key)
            
            # 2. Transform
            metadata, local_pcd = self.transform_data(local_laz)
            
            # 3. Load
            self.load_to_aws(local_pcd, metadata)
            
            logger.info("=== ✨ ETL Pipeline Finished Successfully ===")
            
        except Exception as e:
            logger.critical("=== 💀 Pipeline Failed ===")
            logger.error(e)

if __name__ == "__main__":
    # === CONFIGURATION ===
    # USGS Public Data Bucket (Requester Pays)
    USGS_BUCKET = "usgs-lidar-public"
    
    # SAMPLE KEY
    # Note: USGS structure changes. If this fails, browse the bucket via AWS CLI to find a valid key.
    # Current Sample: TN 27 County Project (2015)
    SAMPLE_KEY = "USGS_LPC_TN_27County_2015_LAS_2019/LAS/16SDF370075.laz" 
    
    # Initialize and Run
    etl = LidarETL()
    etl.run_pipeline(USGS_BUCKET, SAMPLE_KEY)