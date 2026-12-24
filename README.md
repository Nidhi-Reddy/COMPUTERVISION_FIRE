# 🔥 FireVision – Forest Fire and Smoke Detection System

FireVision is an AI-powered forest fire and smoke detection system that uses Deep Learning, Computer Vision, satellite observations, and weather information to detect forest fires, monitor active fire hotspots, forecast fire spread, and support emergency response planning.

## 🚀 Features

- 🔥 **Fire and Smoke Detection:** Detect fire and smoke from images and videos.
- 🤖 **Deep Learning Models:** Uses EfficientNet-B0, ConvNeXt-Tiny, DINOv2, ResNet-50, and YOLO.
- 🎥 **Video Analysis:** Analyse video sequences for fire and smoke detection.
- 🌦️ **Weather Robustness:** Evaluate detection under fog, rain, haze, glare, and low-light conditions.
- 🛰️ **Satellite Monitoring:** Monitor active fire hotspots using NASA FIRMS.
- 🌍 **Fire Spread Forecasting:** Estimate fire spread using wind, terrain, slope, and fuel information.
- 🚒 **Resource Planning:** Simulate emergency response and resource allocation.
- 📊 **Interactive Dashboard:** Visualise detection results, incidents, forecasts, resources, and alerts.
- 🧠 **Explainable AI:** Generate Grad-CAM visual explanations.
- 🔔 **Notifications:** Optional API and Telegram notification integration.

## 🛠️ Technologies Used

- Python
- PyTorch
- OpenCV
- Ultralytics YOLO
- Streamlit
- NumPy and Pandas
- Scikit-learn
- Matplotlib and Plotly
- FastAPI
- SQLite
- NASA FIRMS
- Open-Meteo
- Copernicus DEM
- ESA WorldCover

## 📁 Project Structure

```text
computervision/
│
├── app/
│   ├── command_app.py       # Main FireVision Command dashboard
│   ├── app.py               # Simple detection application
│   └── ui.py                # Shared dashboard UI components
│
├── src/
│   └── firevision/
│       ├── command/         # Satellite, incident and geometry tools
│       ├── service/         # API, database and notification services
│       ├── inference.py     # Model inference
│       ├── metrics.py       # Evaluation metrics
│       ├── temporal.py      # Video/temporal logic
│       ├── segment.py       # Fire and smoke segmentation
│       └── explain.py       # Grad-CAM explanations
│
├── fireline/                # Fire-spread and response simulation
├── config/                  # Project configuration
├── scripts/                 # Data preparation, training and evaluation
├── models/                  # Model weights and deployment configuration
├── data/                    # Dataset and prepared data
├── demo/                    # Sample images and videos
├── docs/                    # Reports, figures and screenshots
├── results/                 # Experiment results
├── deploy/                  # Deployment configuration
│
├── DATASETS.md              # Dataset licences and citations
├── requirements.txt
├── requirements-service.txt
├── Dockerfile
└── docker-compose.yml
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace `YOUR-USERNAME` and `YOUR-REPOSITORY` with your GitHub details.

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

Start the main FireVision dashboard:

```bash
streamlit run app/command_app.py
```

Alternatively, run the simple detection application:

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal.

## 🧪 Using the Demo

1. Start the FireVision Command application.
2. Select **Load demo** in the sidebar.
3. Explore the dashboard pages.
4. View fire detection, incident information, forecasting, resources, and alerts.
5. Alternatively, select a sample image or video and run the detection analysis.

Some features require an internet connection to retrieve pretrained weights, satellite observations, weather information, and terrain data.

## 🔑 Optional API Configuration

Live NASA FIRMS satellite monitoring requires a FIRMS API key.

Set the environment variable:

**Windows PowerShell:**

```powershell
$env:FIRMS_MAP_KEY="YOUR_FIRMS_MAP_KEY"
```

**Linux / macOS:**

```bash
export FIRMS_MAP_KEY="YOUR_FIRMS_MAP_KEY"
```

Never upload API keys, passwords, or private tokens to GitHub.

## 🌐 Optional API Service

Install additional dependencies:

```bash
pip install -r requirements-service.txt
```

Start the API service:

```bash
PYTHONPATH=src uvicorn firevision.service.api:app --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

For Docker deployment:

```bash
docker compose up --build
```

## 📊 Experiments and Training

The `scripts/` directory contains scripts for:

- Dataset preparation
- Model training
- Feature extraction
- Model comparison
- Video analysis
- Weather robustness evaluation
- YOLO training
- Model evaluation

CPU experiment pipeline:

```bash
bash run_all_cpu.sh
```

GPU training:

```bash
bash scripts/gpu_train_all.sh
```

Refer to `DATASETS.md` for dataset sources, licences, and citations.

## 📚 Datasets and Data Sources

This project uses publicly available datasets and external data services, including:

- **D-Fire:** Fire and smoke image dataset.
- **PYRONEAR-2025:** Wildfire video sequences.
- **NASA FIRMS:** Active-fire satellite observations.
- **Copernicus DEM:** Elevation data.
- **ESA WorldCover:** Land-cover information.
- **Open-Meteo:** Weather information.
- **OpenStreetMap:** Geographical resources.

Refer to `DATASETS.md` for detailed dataset information and licence requirements.

## 🧪 Testing

Run the available tests:

```bash
python -m pytest -q tests
```

## ⚠️ Limitations

- Detection accuracy depends on image quality, lighting, and training data.
- Live satellite and weather features depend on external services.
- Fire-spread forecasting provides estimates based on configured parameters.
- Results should be verified before making real-world emergency decisions.

## 🔮 Future Improvements

- Improve fire and smoke detection accuracy.
- Enhance real-time monitoring.
- Integrate additional satellite data sources.
- Improve fire-spread forecasting.
- Expand deployment to edge devices.

## 📄 License

Add the appropriate licence for your project code.

Third-party datasets and pretrained models remain subject to their respective licences. Refer to `DATASETS.md` for details.
