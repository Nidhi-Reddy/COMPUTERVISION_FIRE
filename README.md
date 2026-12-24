**🔥 FireVision – Forest Fire and Smoke Detection System**

FireVision is a computer vision and wildfire-response project designed to detect forest fires and smoke from images and videos, monitor active fire hotspots using satellite data, and support fire-spread forecasting and response planning.

The project combines deep learning, computer vision, satellite observations, weather information, terrain data, and fire-spread simulation in an interactive command-centre application.
🚀 Key Features
- Fire and smoke detection: Analyse images and videos using trained computer vision models.
- Multiple model experiments: Compare EfficientNet-B0, ConvNeXt-Tiny, DINOv2 ViT-S/14, ResNet-50, and YOLO-based detection.
- Video analysis: Use temporal information to support early smoke detection and alerting.
- Weather robustness: Evaluate model behaviour under simulated conditions such as fog, rain, haze, glare, and low light.
- Satellite hotspot monitoring: Retrieve or replay NASA FIRMS active-fire observations.
- Fire-spread forecasting: Estimate potential spread using wind, terrain, slope, and fuel information.
- Resource planning: Simulate response resources and compare dispatch strategies.
- Interactive dashboard: Explore detection, incident information, forecasts, resources, disruptions, and alerts.
- Explainable AI: Generate Grad-CAM visual explanations for model predictions.
- API and notifications: Optional FastAPI service, SQLite storage, and Telegram notification integration.
Fire-spread and response outputs are simulations and planning estimates. They should not be treated as verified operational predictions or a replacement for professional emergency services.

🛠️ Technologies Used
- Python
- PyTorch and TorchVision
- Ultralytics YOLO
- OpenCV
- Streamlit
- Scikit-learn, NumPy, and Pandas
- Matplotlib and Plotly
- FastAPI
- SQLite
- NASA FIRMS
- Open-Meteo
- Copernicus DEM
- ESA WorldCover
📁 Project Structure
computervision/
├── app/
│   ├── command_app.py       # Main FireVision Command dashboard
│   ├── app.py               # Simple detection application
│   └── ui.py                # Shared dashboard UI components
├── src/
│   └── firevision/
│       ├── command/         # Satellite, incident, geometry and related tools
│       ├── service/         # API, database and notification services
│       ├── inference.py     # Model inference
│       ├── metrics.py       # Evaluation metrics
│       ├── temporal.py      # Video/temporal logic
│       ├── segment.py       # Fire and smoke segmentation
│       └── explain.py       # Grad-CAM explanations
├── fireline/                # Fire-spread and response simulation
├── config/                  # Project configuration
├── scripts/                 # Data preparation, training and evaluation
├── models/                  # Model weights and deployment configuration
├── data/                    # Bundled and locally prepared data
├── demo/                    # Sample images and videos
├── docs/                    # Project report, figures and screenshots
├── results/                 # Experiment results
├── deploy/                  # Deployment configuration
├── DATASETS.md              # Dataset licences and citations
├── requirements.txt
├── requirements-service.txt
├── Dockerfile
└── docker-compose.yml
⚙️ Installation
1. Clone the repository
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
Replace YOUR-USERNAME and YOUR-REPOSITORY with your GitHub username and repository name.
2. Create a virtual environment
Windows:
python -m venv .venv
.venv\Scripts\activate
Linux / macOS:
python3 -m venv .venv
source .venv/bin/activate
3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
4. Run the application
Start the full FireVision Command dashboard:
streamlit run app/command_app.py
Alternatively, run the simple detection application:
streamlit run app/app.py
Open the local URL displayed in your terminal by Streamlit.
🧪 Using the Demo
1. Start the FireVision Command application.
2. Select Load demo in the sidebar to load the bundled demonstration scenario.
3. Explore the dashboard pages to view detection, incident details, forecasting, resources, and alerts.
4. Alternatively, open the detection page, select a sample image or video, and run the analysis.
Some features require an internet connection to retrieve pretrained weights, live satellite observations, weather information, or terrain and land-cover data.
🔑 Optional API Configuration
Live NASA FIRMS satellite monitoring requires a FIRMS map key.

Set the environment variable before starting the application:

Windows PowerShell:
$env:FIRMS_MAP_KEY="YOUR_FIRMS_MAP_KEY"
Linux / macOS:
export FIRMS_MAP_KEY="YOUR_FIRMS_MAP_KEY"
You can also enter the key in the application if the interface provides that option.

Never commit API keys, passwords, bot tokens, or other secrets to GitHub.
🌐 Optional API Service
Install the additional service dependencies:
pip install -r requirements-service.txt
Configure the required environment variables, including an administrator username and a strong password.

Linux / macOS:
export FIREVISION_ADMIN_USER="admin"
export FIREVISION_ADMIN_PASSWORD="YOUR_STRONG_PASSWORD"
Start the API:
PYTHONPATH=src uvicorn firevision.service.api:app --port 8000
API documentation is available at:
http://localhost:8000/docs
For container-based deployment, configure your environment file and use:
docker compose up --build
Do not upload a real .env file containing secrets.
📊 Experiments and Training
The scripts/ directory contains scripts for dataset preparation, feature extraction, model comparison, video analysis, weather robustness evaluation, YOLO training, and final evaluation.

The project also includes a CPU experiment pipeline:
bash run_all_cpu.sh
For GPU-based training, see:
scripts/gpu_train_all.sh
The training scripts may require downloading datasets and pretrained model weights. Refer to DATASETS.md for dataset sources, licences, and citations.
📚 Datasets and Acknowledgements
This project uses publicly released datasets and external data services, including:
- D-Fire: Fire and smoke image dataset.
- PYRONEAR-2025: Wildfire video sequences.
- NASA FIRMS: Active-fire satellite observations.
- Copernicus DEM: Elevation data.
- ESA WorldCover: Land-cover information.
- Open-Meteo: Weather forecast and historical weather data.
- OpenStreetMap: Optional geographical resources.
Dataset contents are not all redistributed with this repository. Some data and pretrained weights are downloaded separately when required.

Please read [DATASETS.md](DATASETS.md) for detailed dataset licences, attribution requirements, model-weight licences, and academic references. Follow the original terms when downloading or using each dataset.
🧪 Tests
Run the available test suite from the project root:
python -m pytest -q tests

⚠️ Limitations
- Detection accuracy depends on image quality, lighting, camera position, and the training data.
- Live satellite and weather features depend on external services and internet availability.
- Fire-spread simulations use configured assumptions and estimated parameters.
- Results should be independently verified before any real-world response decision.
- Some training and evaluation workflows require substantial storage, memory, and GPU resources.
  
🔮 Future Improvements
- Improve detection performance across different weather and lighting conditions.
- Expand validation using additional real-world fire and smoke footage.
- Improve real-time camera and satellite data integration.
- Further validate fire-spread estimates against observed fire progression.
- Improve deployment for edge devices and low-resource environments.

📄 License
Add the licence you intend to use for your own project code.

Third-party datasets, pretrained weights, and external resources remain subject to their respective licences. See [DATASETS.md](DATASETS.md) before redistribution or commercial use.
