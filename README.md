# LiDAR ETL & Visualization Project

This project fetches 3D LiDAR data (LAZ format) from USGS, processes it, and provides an interactive 3D visualization dashboard.

### 1. Directory Structure

1. lidar_etl.py: Core logic for downloading and processing LAZ files.

2. dashboard.py: Streamlit app for visualizing the point clouds.

3. aws_setup.py: Utilities for setting up AWS S3 storage.

4. .github/workflows: CI/CD pipeline for testing and linting.

## 2. Setup

**a. Install Dependencies**

```cmd
pip install -r requirements.txt
```


**b. Run Locally**

To start the visualization dashboard:
```cmd
streamlit run dashboard.py
```

**c. Run Tests**

```
pytest
```


**Note: Pending Work**
## 3. Containarization
Docker (Optional)
You can containerize this application for deployment on AWS ECS/EKS.