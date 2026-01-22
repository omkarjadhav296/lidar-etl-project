import os
import boto3
import streamlit as st
import pandas as pd
import open3d as o3d
import numpy as np
import plotly.graph_objects as go
from dotenv import load_dotenv

# 1. Load Environment Variables & Page Config
load_dotenv()
st.set_page_config(
    page_title="LiDAR Data Visualizer",
    page_icon="🧊",
    layout="wide"
)

# --- AWS Utility Functions ---

@st.cache_resource
def get_aws_session():
    """
    Creates a cached AWS session to reuse connections.
    """
    return boto3.Session(
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION", "us-east-1")
    )

def get_metadata_from_dynamodb(table_name):
    """
    Scans DynamoDB to get a list of all processed LiDAR files.
    """
    session = get_aws_session()
    dynamodb = session.resource('dynamodb')
    
    try:
        table = dynamodb.Table(table_name)
        # Note: In a production app with millions of items, use Query instead of Scan
        response = table.scan()
        data = response.get('Items', [])
        return data
    except Exception as e:
        st.error(f"Error connecting to DynamoDB: {e}")
        return []

def download_pcd_from_s3(bucket, key):
    """
    Downloads the specific .pcd file from S3 to a temporary local folder for visualization.
    """
    session = get_aws_session()
    s3 = session.client('s3')
    
    # Create a temporary path
    os.makedirs("downloads", exist_ok=True)
    filename = key.split('/')[-1]
    local_path = f"downloads/temp_{filename}"
    
    try:
        s3.download_file(bucket, key, local_path)
        return local_path
    except Exception as e:
        st.error(f"Error downloading file from S3: {e}")
        return None

# --- Visualization Functions ---

def visualize_pcd(file_path):
    """
    Reads a local .pcd file, downsamples it for browser performance,
    and returns a Plotly 3D Figure.
    """
    # Read the point cloud using Open3D
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)
    
    # Browser Performance Safety: Downsample if too large
    # Rendering millions of points will crash the browser tab.
    max_points = 20000 
    if len(points) > max_points:
        indices = np.random.choice(len(points), max_points, replace=False)
        points = points[indices]
    
    # Create 3D Scatter Plot
    fig = go.Figure(data=[go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(
            size=2,
            color=points[:, 2],  # Color by Height (Z-axis)
            colorscale='Viridis',
            opacity=0.8
        )
    )])
    
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        margin=dict(r=0, b=0, l=0, t=0),
        height=600
    )
    return fig

# --- Main Application Layout ---

def main():
    st.title("🛰️ 3D LiDAR Data Explorer")
    st.markdown("Browse processed datasets from **DynamoDB** and visualize them from **S3**.")

    # Sidebar: Status & Config
    with st.sidebar:
        st.header("AWS Configuration")
        bucket_name = os.getenv("TARGET_S3_BUCKET")
        table_name = os.getenv("DYNAMODB_TABLE")
        
        if bucket_name and table_name:
            st.success("✅ configuration loaded")
            st.info(f"**Bucket:** {bucket_name}")
            st.info(f"**Table:** {table_name}")
        else:
            st.error("❌ .env configuration missing")

        if st.button("Refresh Data Catalog"):
            st.cache_data.clear()

    # 1. Fetch Data
    if not table_name:
        st.warning("Please configure your .env file.")
        return

    data = get_metadata_from_dynamodb(table_name)
    
    if not data:
        st.info("No data found in DynamoDB. Run 'lidar_etl.py' to process some files first.")
        return

    # 2. Display Data Catalog
    df = pd.DataFrame(data)
    
    # Data cleaning for display: Convert Decimal objects to strings
    for col in df.columns:
        df[col] = df[col].astype(str)

    st.subheader("📚 Dataset Catalog")
    st.dataframe(
        df, 
        use_container_width=True,
        column_config={
            "s3_url": st.column_config.LinkColumn("S3 Link"),
            "processing_timestamp": st.column_config.NumberColumn("Timestamp", format="%f")
        }
    )

    # 3. Visualization Section
    st.divider()
    st.subheader("👁️ 3D Visualization")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.write("Select a dataset to load:")
        selected_id = st.selectbox("Lidar ID", df['lidar_id'])
        
        # Get details for selected item
        selected_row = df[df['lidar_id'] == selected_id].iloc[0]
        st.json(selected_row.to_dict())

    with col2:
        if st.button(f"Load & Visualize {selected_id}", type="primary"):
            s3_url = selected_row.get('s3_url', '')
            
            # Extract Key from S3 URL (s3://bucket/key -> key)
            if s3_url.startswith("s3://"):
                s3_key = "/".join(s3_url.replace("s3://", "").split("/")[1:])
                
                with st.spinner("Downloading from S3 and processing 3D model..."):
                    local_pcd = download_pcd_from_s3(bucket_name, s3_key)
                    
                    if local_pcd:
                        fig = visualize_pcd(local_pcd)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Clean up local file
                        if os.path.exists(local_pcd):
                            os.remove(local_pcd)
            else:
                st.error("Invalid S3 URL in metadata.")

if __name__ == "__main__":
    main()