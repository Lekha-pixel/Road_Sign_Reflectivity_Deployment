# RoadSight AI – Road Sign Reflectivity Detection for Proactive Road Safety

An AI-powered road sign detection and visual reflectivity classification system designed to support proactive road safety and maintenance.

## 1. Project Overview

Road signs can lose their visibility over time due to weathering, UV exposure, dust accumulation and material degradation. Reduced visibility, particularly at night, can affect road safety.

**RoadSight AI** uses deep learning and instance segmentation to detect road signs and classify them into two visual categories:

- Reflective
- Non-Reflective

The project explores multiple YOLO architectures, compares their performance, selects a suitable model and integrates MLflow for experiment tracking and model management. The selected model is deployed through an interactive Streamlit application.

## 2. Project Objectives

- Detect road signs in images.
- Classify detected signs as Reflective or Non-Reflective.
- Evaluate multiple YOLO model architectures.
- Compare detection and segmentation performance.
- Select the most suitable model using defined evaluation criteria.
- Implement experiment tracking and model versioning using MLflow.
- Deploy the selected model through Streamlit.

## 3. Dataset Overview

The project uses Version 7 of the road sign reflectivity dataset.

| Dataset split | Images |
|---|---:|
| Training | 1,420 |
| Validation | 153 |
| Testing | 152 |
| Test instances | 294 |

**Classes:**
1. Non-Reflective
2. Reflective

The dataset is not included in this GitHub repository because of its size. It must be obtained separately to reproduce training and evaluation.

## 4. Model Training

Five YOLO architectures were trained and evaluated using separate Google Colab notebooks.

| Model | Training notebook |
|---|---|
| YOLO11s | `Road_sign_v7_yolo11s.ipynb` |
| YOLO11n | `Road_sign_v7_yolo11n.ipynb` |
| YOLO26n | `Road_sign_v7_yolo26n.ipynb` |
| YOLO26s | `Road_sign_v7_yolo26s.ipynb` |
| YOLOv8n | `Road_sign_v7_yolo8n.ipynb` |

The training notebooks are available in the `training/` directory.

## 5. Model Evaluation and Comparison

The models were evaluated using:

- Precision
- Recall
- mAP@50
- mAP@50–95
- Mask precision and recall
- Mask mAP@50 and mAP@50–95

A custom matched-object classification accuracy metric was also used to assess classification performance on matched ground-truth and predicted objects.

### Model comparison

| Model | Box mAP50–95 | Mask mAP50–95 | Matched-object accuracy |
|---|---:|---:|---:|
| YOLO11s | 0.757 | 0.722 | 98.39% |
| YOLO11n | 0.742 | 0.685 | 95.20% |
| YOLO26n | 0.737 | 0.701 | 96.81% |
| YOLOv8n | 0.7347 | 0.6829 | 91.94% |
| YOLO26s | 0.762 | 0.710 | 97.20% |

### Selected model: YOLO11s-seg Version 7

YOLO11s was selected for deployment based on the project's model-selection criteria:

- Minimum matched-object accuracy: 95%.
- Minimum mask mAP@50–95: 0.68.

YOLO11s achieved the highest matched-object accuracy (98.39%) and the highest mask mAP@50–95 (0.722) among the evaluated models.

Although YOLO26s achieved higher box mAP@50–95, YOLO11s offered stronger segmentation performance and classification results according to the project's priorities.

## 6. MLOps Implementation

MLflow is used for experiment tracking and model management.

### Experiment tracking

The five model evaluation runs were imported into the MLflow experiment:

`RoadSight_AI_Model_Experiments_V7`

The experiment records model evaluation metrics and associated model artifacts.

### Automated model selection

The `model_selection.py` script:

- Retrieves evaluation runs from MLflow.
- Excludes runs without the required evaluation metrics.
- Applies the defined selection thresholds.
- Compares eligible models.
- Ranks models according to project-specific selection criteria.
- Saves the comparison and selected-model information.

### Model registry

The selected YOLO11s model was packaged using an MLflow PyFunc wrapper and registered under:

**Registered model:** `RoadSightAI_YOLO11s_V7`

**Model version:** `1`

**Registry status:** READY

The wrapper is available at:

`mlops/registry/roadsight_yolo_wrapper.py`

The MLflow registry manages the packaged model, while the Streamlit application uses the original Ultralytics YOLO checkpoint for inference.

## 7. Streamlit Deployment

The selected YOLO11s-seg model is integrated into an interactive Streamlit application.

### Application features

- Upload road sign images.
- Detect road signs using YOLO11s-seg.
- Classify detected signs as Reflective or Non-Reflective.
- Display detection confidence scores.
- Visualize detection and segmentation results.
- Display class-wise detection counts.
- Download annotated images.

The application uses the Ultralytics YOLO framework for inference.

## 8. Project Structure

```text
Road_Sign_Reflectivity_Deployment/
│
├── training/
│   ├── Road_sign_v7_yolo11s.ipynb
│   ├── Road_sign_v7_yolo11n.ipynb
│   ├── Road_sign_v7_yolo26n.ipynb
│   ├── Road_sign_v7_yolo26s.ipynb
│   └── Road_sign_v7_yolo8n.ipynb
│
├── mlops/
│   ├── model_selection.py
│   ├── model_comparison.csv
│   ├── selected_model.json
│   ├── mlflow_import_summary.csv
│   │
│   └── registry/
│       └── roadsight_yolo_wrapper.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Installation and Execution

### Prerequisites

- Python
- Git
- Required Python dependencies
- Selected YOLO11s-seg model checkpoint

### Step 1: Clone the repository

```bash
git clone https://github.com/Lekha-pixel/Road_Sign_Reflectivity_Deployment.git
cd Road_Sign_Reflectivity_Deployment
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

Install a compatible PyTorch build separately if required by your hardware and CUDA configuration.

### Step 4: Add the model checkpoint

Place the selected YOLO11s-seg checkpoint at:

```text
models/best.pt
```

The model weights are not included in this repository and must be obtained separately.

### Step 5: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 10. Important Notes

- The dataset, model weights, virtual environments and MLflow database are excluded from this repository.
- Training notebooks require access to the corresponding dataset and a compatible execution environment.
- MLflow tracking and registry information must be configured separately when reproducing the MLOps workflow.
- The application classifies visual reflectivity categories; it does not directly measure physical retroreflectivity.
- Model performance is based on the evaluation dataset and does not guarantee real-world road safety improvements.

## 11. Future Improvements

- Implement automated CI/CD workflows.
- Containerize the application where appropriate.
- Integrate model and application monitoring.
- Introduce model drift detection.
- Develop automated model retraining and validation workflows.

## 12. Technologies Used

- Python
- YOLO (Ultralytics)
- PyTorch
- MLflow
- Streamlit
- Google Colab
- Git and GitHub
- OpenCV
- Pandas

---

**Project:** Road Sign Reflectivity Detection for Proactive Road Safety  
**Deployment Model:** YOLO11s-seg Version 7  
**Application:** Streamlit  
**Experiment Tracking and Model Registry:** MLflow