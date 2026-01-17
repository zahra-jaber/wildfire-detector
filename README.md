# Wildfire Detection System

An intelligent system combining real-time satellite data, deep learning, and interactive visualization to automatically verify wildfire alerts and filter false positives from thermal anomaly detections.

## Overview

This project addresses the challenge of false positive wildfire alerts (such as prescribed burns or industrial fires) by analyzing satellite imagery with a trained deep learning model. The system provides automated verification with transparent confidence scores to assist decision-making in wildfire monitoring.

## Features

- **Real-time Data**: Automatic retrieval of active wildfire events via NASA EONET API
- **Satellite Imagery**: Downloads high-resolution Sentinel-2 images (10m/pixel) through Google Earth Engine
- **AI Analysis**: ResNet18-based classifier trained on wildfire imagery dataset
- **Interactive Interface**: Web-based dashboard with global map visualization
- **Manual Analysis**: Upload and analyze custom images
- **Transparent Results**: Binary classification (Fire/No Fire) with confidence scores

## Technology Stack

### Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| **Python** | 3.10+ | Programming language |
| **PyTorch** | 2.1.1 | Deep learning framework |
| **torchvision** | 0.16.1 | Computer vision models and transforms |
| **NumPy** | 1.26.2 | Numerical computing and array operations |
| **Pillow** | 10.1.0 | Image processing and manipulation |

### Web Interface

| Library | Version | Purpose |
|---------|---------|---------|
| **Streamlit** | 1.29.0 | Web application framework |
| **Folium** | 0.15.1 | Interactive map visualization |
| **streamlit-folium** | 0.16.0 | Streamlit-Folium integration |

### Data Processing

| Library | Version | Purpose |
|---------|---------|---------|
| **pandas** | 2.1.4 | Data manipulation and analysis |
| **earthengine-api** | 0.1.384 | Google Earth Engine Python API |
| **requests** | 2.31.0 | HTTP library for API calls |

### External APIs

#### 1. NASA EONET API
- **URL**: https://eonet.gsfc.nasa.gov/api/v3
- **Purpose**: Retrieve real-time wildfire events worldwide
- **Endpoint**: `/events?category=wildfires&status=open&limit=10`
- **Authentication**: Not required
- **Response Format**: JSON
- **Data Provided**: 
  - Wildfire locations (latitude, longitude)
  - Event titles and descriptions
  - Event status (open/closed)
  - Event dates

#### 2. Google Earth Engine API
- **Purpose**: Access and process Sentinel-2 satellite imagery
- **Dataset Used**: `COPERNICUS/S2_SR_HARMONIZED`
- **Authentication**: Required (OAuth2)
- **Image Resolution**: 10m/pixel
- **Bands Used**: B4 (Red), B3 (Green), B2 (Blue)
- **Features**:
  - Cloud filtering (<50% cloud coverage)
  - Date range filtering (last 30 days)
  - Geographic area selection (5km buffer)

## Project Structure

```
WildFire Detector/
├── fire_detector_professional.py   # Main Streamlit application
├── train_classifier.py              # Model training script
├── test_model.py                    # Model testing script
├── requirements.txt                 # Python dependencies
├── screens                          # l'interface
├── README.md                        # Project documentation
├── .gitignore                       # Git ignore rules
├── models/
│   └── fire_classifier.pth          # Trained model weights
├── utils/
│   └── preprocessing.py             # Image preprocessing utilities
└── requirements/                    # Additional requirements
```

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager
- Google Earth Engine account (for satellite imagery access)
- Internet connection for API access

## Usage

### Running the Web Application

```bash
streamlit run fire_detector_professional.py
```

The application will open in your browser at `http://localhost:8501`

### Application Modes

1. **Automatic Detection Mode**
   - View recent wildfire alerts on world map
   - Click on any fire location
   - Automatic satellite image download and analysis
   - AI prediction with confidence score

2. **Manual Analysis Mode**
   - Upload custom images (JPG, PNG)
   - Drag-and-drop interface
   - Instant AI-powered analysis

### Testing the Model

Test with synthetic data:
```bash
python test_model.py
```

Test with your own image:
```bash
python test_model.py image.jpg
```

### Training the Model

```bash
python train_classifier.py
```

**Note**: Requires wildfire dataset (not included in repository due to size constraints)

## Model Architecture

### ResNet18 Deep Learning Model

- **Base Architecture**: ResNet18 (Residual Network with 18 layers)
- **Pretrained Weights**: ImageNet (transfer learning)
- **Modification**: Custom fully connected layer for binary classification
- **Input Shape**: RGB images (224x224 pixels)
- **Output**: 
  - Class 0: No Fire
  - Class 1: Fire Detected
- **Activation**: Softmax for probability distribution
- **Training Dataset**: Kaggle Wildfire Prediction Dataset

## Dataset

### Training Dataset Information

The model is trained on the **Wildfire Prediction Dataset** containing approximately 24,000 images.

**Dataset Structure:**
```
datasets_detec/
├── Data/
│   ├── Train_Data/
│   │   ├── Fire/          # Images with fire
│   │   └── Non_Fire/      # Images without fire
│   └── Test_Data/
│       ├── Fire/
│       └── Non_Fire/
```

### Dataset Download

Due to size constraints (several GB), the dataset is **not included** in this repository.

**Option 1: Kaggle Dataset (Recommended)**
- Source: [Wildfire Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset)
- Direct download from Kaggle
- Or use Kaggle API:
```bash
kaggle datasets download -d abdelghaniaaba/wildfire-prediction-dataset
unzip wildfire-prediction-dataset.zip -d datasets_detec/
```

**Option 2: Alternative Sources**
- Google Drive: [Contact repository maintainer for link]
- Custom dataset: You can use your own wildfire images following the same structure

### Dataset Preparation

After downloading:
1. Extract the dataset to the project root directory
2. Ensure the structure matches: `datasets_detec/Data/Train_Data/` and `Test_Data/`
3. Run the training script: `python train_classifier.py`

### Image Preprocessing Pipeline

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

## API Integration Details

### NASA EONET Integration

```python
url = "https://eonet.gsfc.nasa.gov/api/v3/events"
params = {
    "category": "wildfires",
    "status": "open",
    "limit": 10
}
response = requests.get(url, params=params)
```

### Google Earth Engine Integration

```python
# Point of interest
point = ee.Geometry.Point([longitude, latitude])
region = point.buffer(5000).bounds()

# Sentinel-2 image collection
s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(point)
    .filterDate(start_date, end_date)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 50))
    .sort('CLOUDY_PIXEL_PERCENTAGE')
    .first()

# RGB visualization
rgb = s2.select(['B4', 'B3', 'B2'])
```

## Results Interpretation

### Output Format
- **Fire Detected**: Red indicator with flame icon
- **No Fire Detected**: Green indicator with checkmark
- **Confidence Score**: Percentage value (0-100%)

### Confidence Thresholds
- **High Confidence**: >70%
- **Medium Confidence**: 50-70%
- **Low Confidence**: <50%

## Limitations

- Satellite imagery availability depends on:
  - Cloud cover percentage
  - Sentinel-2 revisit time (5 days)
  - Geographic location
- Model trained on specific dataset (may need retraining for different regions)
- Google Earth Engine authentication required for full functionality
- Internet connection mandatory for API access
- Real-time processing depends on network speed

## Troubleshooting

### Common Issues

1. **Google Earth Engine Error**
   - Solution: Run `earthengine authenticate` in terminal
   - Verify project ID in configuration

2. **Model Not Found**
   - Solution: Run `train_classifier.py` first
   - Ensure `models/fire_classifier.pth` exists

3. **No Satellite Images**
   - Cause: High cloud cover or no recent images
   - Solution: Try different date range or location

4. **Streamlit Connection Error**
   - Solution: Check if port 8501 is available
   - Try: `streamlit run fire_detector_professional.py --server.port 8502`

## Performance Metrics

- **Image Processing**: ~2-3 seconds per image
- **Model Inference**: <1 second on CPU
- **Satellite Download**: 5-10 seconds (network dependent)
- **UI Response**: Near real-time

## Future Improvements

- Multi-class classification (wildfire, prescribed burn, industrial fire)
- Historical trend analysis and time-series visualization
- Email/SMS alert notification system
- Mobile application (iOS/Android)
- Enhanced model with attention mechanisms
- Integration with weather data (wind, temperature, humidity)
- Terrain analysis integration (slope, vegetation type)
- Multi-language support
- User authentication system
- Database for historical records

## Acknowledgments

- **NASA EONET** - For providing real-time wildfire event data
- **Google Earth Engine** - For satellite imagery access and processing capabilities
- **Kaggle Community** - For wildfire datasets and resources
- **PyTorch Team** - For the deep learning framework
- **Streamlit** - For the web application framework


