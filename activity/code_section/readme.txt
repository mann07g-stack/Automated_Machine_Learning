CODE SECTION README
Project: Automated_Machine_Learning

1) Source Code Structure
- main.py: CLI entry point for module runs
- dashboard.py: Streamlit dashboard
- src/modules/: core module implementations
  - automl_pipeline.py
  - medical_imaging.py
  - face_recognition_system.py
  - object_detection.py
  - gesture_tracking.py
  - segmentation.py
  - matlab_integration.py
- src/utils/: config, data loading, metrics helpers
- notebooks/: workflow notebooks (01 to 07)
- models/: trained model outputs
- results/: generated charts, metrics, and logs
- data/: datasets and processed outputs

2) Dataset Links and Details
A) sklearn Digits
- Link: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- Used in: notebooks/01_AutoML_Training.ipynb
- Task: multi-class digit classification

B) CIFAR-10
- Link: https://www.cs.toronto.edu/~kriz/cifar.html
- Used in: notebooks/02_Medical_Imaging_CNN.ipynb (binary subset proxy)
- Task: transfer learning based binary classification demo

C) Synthetic generated data
- Gesture and segmentation notebooks generate synthetic inputs for reproducible pipeline checks.

3) Environment Setup
A) Create and activate virtual environment (if needed)
- Windows PowerShell:
  env\Scripts\Activate.ps1

B) Install dependencies
- pip install -r requirements.txt

4) How to Run Code
A) Run module demos from CLI
- python main.py --module demo
- python main.py --module automl
- python main.py --module medical_imaging
- python main.py --module segmentation
- python main.py --module matlab

B) Run notebooks in order
- notebooks/01_AutoML_Training.ipynb
- notebooks/02_Medical_Imaging_CNN.ipynb
- notebooks/03_Object_Detection_Demo.ipynb
- notebooks/04_Face_Recognition_Demo.ipynb
- notebooks/05_Gesture_Tracking_Classifier.ipynb
- notebooks/06_Image_Segmentation_UNet.ipynb
- notebooks/07_MATLAB_Integration_Demo.ipynb

5) Output Locations
- Trained models: models/
- Charts, confusion matrices, logs: results/
- MATLAB interoperable output: data/processed/demo_features.mat

6) Notes
- If webcam models/data are unavailable, demos run in fallback mode and still produce output artifacts.
- Notebook execution summary available at results/notebook_execution_summary_2026-03-01.json
