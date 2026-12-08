# RoadSight AI – Road Sign Reflectivity Detection for Proactive Road Safety

An AI-powered road sign detection and visual reflectivity classification system designed to support proactive road safety and maintenance.

## 1. Project Overview

Road signs can lose their visibility over time due to weathering, UV exposure, dust accumulation, and material degradation. Reduced visibility, particularly at night, can affect road safety.

**RoadSight AI** uses deep learning and instance segmentation to detect road signs and classify them into two visual categories:

- Reflective
- Non-Reflective

The project explores multiple YOLO architectures, compares their performance, selects a suitable model, and integrates MLOps practices for experiment tracking, model management, deployment, and monitoring.

The selected YOLO11s-seg model is integrated into an interactive Streamlit application.

## 2. Project Objectives

- Detect road signs in images.
- Classify detected signs as Reflective or Non-Reflective.
- Evaluate multiple YOLO model architectures.
- Compare object detection and instance segmentation performance.
- Select a suitable model using defined evaluation criteria.
- Implement experiment tracking and model management using MLflow.
- Deploy the selected model through Streamlit.
- Monitor application performance and input data characteristics.
- Establish a safe local deployment and validation workflow.

## 3. Dataset Overview

The project uses Version 7 of the road sign reflectivity dataset.

| Dataset split | Images |
|---|---:|
| Training | 1,420 |
| Validation | 153 |
| Testing | 152 |
| **Total** | **1,725** |

The test dataset contains 294 annotated instances.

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

The training notebooks are maintained in the `training/` directory.

## 5. Model Evaluation and Comparison

The five YOLO models were evaluated using object detection and instance segmentation metrics.

Evaluation metrics include:

- **Precision:** Proportion of predicted detections that are correct.
- **Recall:** Proportion of actual objects successfully detected.
- **mAP@50:** Mean Average Precision at an IoU threshold of 0.50.
- **mAP@50–95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95.

Both bounding box and segmentation mask metrics were considered.

### Model Performance Comparison

| Model | Box Precision | Box Recall | Box mAP@50 | Box mAP@50–95 | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.892 | 0.809 | 0.853 | 0.757 | 0.893 | 0.809 | **0.856** | **0.722** |
| YOLO11n | 0.878 | 0.822 | 0.859 | 0.742 | 0.877 | 0.766 | 0.831 | 0.685 |
| YOLO26n | 0.869 | 0.828 | 0.861 | 0.737 | 0.856 | 0.810 | 0.829 | 0.701 |
| YOLOv8n | 0.8282 | 0.7655 | 0.8349 | 0.7347 | 0.8208 | 0.7587 | 0.8234 | 0.6829 |
| YOLO26s | **0.913** | 0.799 | **0.872** | **0.762** | 0.907 | 0.790 | 0.854 | 0.710 |

*Values shown are the recorded model evaluation results.*

### Selected Model: YOLO11s-seg Version 7

YOLO11s-seg was selected based on its instance segmentation performance.

Key results:

- Mask Precision: **0.893**
- Mask Recall: **0.809**
- Mask mAP@50: **0.856**
- Mask mAP@50–95: **0.722**
- Box mAP@50–95: **0.757**

YOLO26s achieved higher bounding box precision and bounding box mAP values. However, YOLO11s achieved the highest mask mAP@50 and mask mAP@50–95.

Since the project emphasizes road sign detection and instance segmentation, segmentation performance was given greater importance during model selection.

Therefore, YOLO11s-seg was selected as the deployment model.

### Automated Model Selection Criteria

The model selection logic applies a minimum mask mAP@50–95 threshold of **0.68**.

Eligible models are ranked using:

1. Mask mAP@50–95
2. Mask mAP@50
3. Mask Precision
4. Mask Recall

Matched-object accuracy is recorded as an evaluation metric but does not determine model eligibility or ranking.

## 6. MLOps Implementation

The project incorporates MLflow, automated testing, local deployment validation, and monitoring components.

### 6.1 MLflow Experiment Tracking

MLflow is used to manage model evaluation experiments and associated artifacts.

The experiment used for the Version 7 comparisons is:

`RoadSight_AI_Model_Experiments_V7`

The experiment contains evaluation runs for the five YOLO architectures.

### 6.2 Automated Model Selection

The model selection implementation is located at:

`mlops/model_selection.py`

The selection logic is maintained in:

`mlops/selection_logic.py`

The workflow:

- Retrieves evaluation runs from MLflow.
- Checks required evaluation metrics.
- Applies the minimum mask mAP@50–95 threshold.
- Compares eligible models.
- Ranks models using segmentation metrics.
- Saves selected-model information.

The MLflow tracking database and artifact paths must be configured for the local environment before running the model selection workflow.

### 6.3 MLflow Model Registry

The registered model is named:

`RoadSightAI_YOLO11s_V7`

The project includes an MLflow PyFunc wrapper:

`mlops/registry/roadsight_yolo_wrapper.py`

A recovered local PyFunc model artifact was successfully loaded using MLflow and tested with an image from the test dataset.

The deployed Streamlit application uses the original Ultralytics YOLO checkpoint at `models/best.pt`, rather than requiring MLflow to load the model for every inference request.

### 6.4 Automated Testing

Automated tests are maintained in the `tests/` directory.

The model selection test suite checks:

- Selection of the expected YOLO11s model.
- Independence of matched-object accuracy from model selection.
- Minimum mask mAP@50–95 eligibility.
- Highest mask mAP@50–95 selection.
- Mask mAP@50 tie-breaking.
- Handling of cases where no model meets the threshold.

The current test suite contains six tests.

### 6.5 Local Deployment Validation

The project includes:

- `deploy.ps1`
- `deploy_candidate.ps1`

The deployment candidate supports validation-only mode, which checks required files, package imports, Python syntax, and automated tests without launching or modifying the running application.

The candidate passed all six automated tests during validation.

## 7. Streamlit Application

The selected YOLO11s-seg model is integrated into an interactive Streamlit application.

Application features:

- Upload road sign images.
- Detect road signs using YOLO11s-seg.
- Classify detected signs as Reflective or Non-Reflective.
- Display detection confidence scores.
- Visualize detection and segmentation results.
- Display class-wise detection counts.
- Download annotated images.

### Inference Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11s-seg |
| Model checkpoint | `models/best.pt` |
| Image size | 640 |
| Confidence threshold | 0.50 |
| IoU threshold | 0.70 |

The application uses the Ultralytics YOLO framework for inference.

## 8. Monitoring Implementation

The project includes local monitoring components to observe application performance and input data characteristics.

### 8.1 Prometheus

Prometheus metrics are exposed by the Streamlit application through a local metrics endpoint.

Metrics include:

- Inference request count.
- Successful inference count.
- Failed inference count.
- Inference duration.
- Detection counts by class.
- Model loading status.

Default local metrics endpoint:

`http://localhost:8000/metrics`

### 8.2 Grafana

Grafana is included for monitoring visualization.

Default local address:

`http://localhost:3000`

### 8.3 Prometheus Server

The Prometheus server is configured as part of the local monitoring environment.

Default local address:

`http://localhost:9090`

### 8.4 Alertmanager

Alertmanager is included in the monitoring environment for alert management.

Default local address:

`http://localhost:9093`

### 8.5 Evidently Data Drift Monitoring

Evidently is used to generate data drift reports based on extracted image features.

The current feature set includes:

- Brightness
- Contrast
- Red channel mean
- Green channel mean
- Blue channel mean
- Sharpness
- File size

The monitoring implementation is located in:

`monitoring/evidently_monitoring.py`

A PowerShell runner is provided at:

`monitoring/run_evidently_scheduled.ps1`

Generated reports are stored in:

`monitoring/reports/`

A Windows Task Scheduler task is configured for recurring report generation.

## 9. Project Structure

```text
Road_Sign_Reflectivity_Deployment/
│
├── .github/
│
├── assets/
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
│   ├── selection_logic.py
│   └── registry/
│       └── roadsight_yolo_wrapper.py
│
├── monitoring/
│   ├── evidently_monitoring.py
│   ├── image_features.py
│   ├── run_evidently_scheduled.ps1
│   └── reports/
│
├── models/
│   └── best.pt
│
├── tests/
│   └── test_model_selection.py
│
├── outputs/
│
├── app.py
├── app_backup.py
├── deploy.ps1
├── deploy_candidate.ps1
├── requirements.txt
├── README.md
└── .gitignore
```

Local virtual environments, model recovery artifacts, backups, and generated monitoring reports are not intended to be committed to the Git repository.

## 10. Installation and Execution

### Prerequisites

- Python 3.10 or a compatible Python environment.
- Git.
- Required Python dependencies.
- Selected YOLO11s-seg model checkpoint.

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

```powershell
.venv\Scripts\Activate.ps1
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

Model weights are not included in this repository and must be obtained separately.

### Step 5: Run the Streamlit application

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

The application also exposes its Prometheus metrics endpoint at:

`http://localhost:8000/metrics`


## 11. Technologies Used

- Python
- YOLO (Ultralytics)
- PyTorch
- MLflow
- Streamlit
- Prometheus
- Grafana
- Alertmanager
- Evidently
- OpenCV
- Pandas
- Pytest
- PowerShell
- Git and GitHub
- Google Colab

---

**Project:** Road Sign Reflectivity Detection for Proactive Road Safety

**Deployment Model:** YOLO11s-seg Version 7

**Application:** Streamlit

**Experiment Tracking and Model Management:** MLflow

**Monitoring:** Prometheus, Grafana, Alertmanager, Evidently

**Deployment Approach:** Local deployment and validation
## Local CI/CD Release Validation

After a successful CI run on the main branch, the local release watcher
can prepare and validate a detached release candidate before production
promotion. Production promotion requires a separate, explicit execution step.
