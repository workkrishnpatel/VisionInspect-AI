# VisionInspect AI: Deep Learning-Based Industrial Defect Detection System

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg?style=flat-square&logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0+-red.svg?style=flat-square&logo=keras)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An end-to-end computer vision platform designed for automated visual quality assurance on manufacturing lines. By replacing traditional, error-prone manual oversight with deep learning networks, VisionInspect AI evaluates product surface images to detect processing anomalies across four distinct structural categories. The pipeline trains, optimizes, and benchmarks five convolutional architectures—culminating in a high-fidelity ResNet50 champion model that delivers 98.61% accuracy deployed inside a Streamlit runtime app.

### Table of Contents

* [Business Problem & Context](#business-problem--context)
* [System Workflow Architecture](#system-workflow-architecture)
* [Dataset Specifications](#dataset-specifications)
* [Modular Pipeline Progressions](#modular-pipeline-progressions)
* [Algorithmic Tournament Leaderboard](#algorithmic-tournament-leaderboard)
* [Champion Model Analysis & Deployment](#champion-model-analysis--deployment)
* [Project Directory Structure](#project-directory-structure)
* [Environment Setup & Installation](#environment-setup--installation)
* [Future Scaling Path](#future-scaling-path)
* [Author Info](#author-info)

### Business Problem & Context

In high-throughput manufacturing environments, relying on manual visual inspections creates severe operational logjams. Manual inspection is expensive, slow, and highly vulnerable to fatigue-driven human error, which directly leads to inconsistent quality metrics and costly post-sale warranty claims. 

VisionInspect AI introduces automated, high-precision visual triage to production environments. Operating directly on structural components like casting and forging outputs, this deep learning framework isolates structural anomalies immediately, allowing facilities to maintain target production speeds, enforce strict structural safety protocols, and minimize industrial material waste.

### System Workflow Architecture

The underlying architecture organizes data preparation, feature extraction, and real-time interface hosting into a production-ready system workflow:




[01_Data_Exploration_EDA] ──> [02_Data_Preprocessing] ──> [03_Model_Training] ──> [04_Model_Evaluation]
│                             │                          │                         │
▼                             ▼                          ▼                         ▼
• Validate Image Paths        • Scale Resolution to Tensor   • Load Base ImageNet      • Run Comparative Loop
• Audit Imbalance Ratios      • Execute Regularized Augs     • Train 5 Frameworks      • Extract Confusion Matrix
• Map Geometric Sizes         • Formulate tf.data Pipeline   • Inject Callback Logic   • Export Champion ResNet50


### Dataset Specifications

* **Dataset Profile:** Industrial Product Defect Classification Dataset (Sourced via Kaggle)
* **Target Categories:** 4 structural classes (`casting`, `forging`, `defect`, `good`)
* **Pipeline Structure:** Divided into rigid `train` and `validation` sub-directories to prevent structural validation data leakage.

### Modular Pipeline Progressions

#### 01_Data_Exploration_EDA.ipynb
* **Integrity Audit:** Analyzed absolute image resolutions and validated multi-directory balance profiles to isolate minority target representations early.
* **Acoustic & Structural Visuals:** Formulated continuous asset plotting arrays to map visual variances across casting boundaries, surface cracks, and flawless target components.

#### 02_Data_Preprocessing.ipynb
* **Tensor Formatting:** Standardized structural inputs across localized dimensional arrays with integrated RGB pixel normalization.
* **Regularized Augmentations:** Applied random geometric variations (Rotations, Horizontal Flips, Zoom factors, Width/Height Shifting, and Brightness adjustments) directly within the pipeline generators to improve general network stability against variations in factory lighting.

#### 03_Model_Training.ipynb
* **Multi-Model Engineering:** Built out a baseline multi-layer CNN from scratch alongside four deep learning architectures pre-fit with ImageNet parameters (`MobileNetV2`, `EfficientNetB0`, `ResNet50`, `DenseNet121`).
* **Optimization Enforcements:** Paired the Adam optimization framework with a strict `CategoricalCrossentropy` objective function. Intercepted training degradations through proactive training callbacks: `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau` for learning rate attenuation.

#### 04_Model_Evaluation_Tournament.ipynb
* **Rigorous Benchmarking:** Evaluated validation feature streams across exact validation structures to record accuracy, precision, recall, and computational latency performance.

### Algorithmic Tournament Leaderboard

| Model Architecture Profile | Multi-Class Accuracy | Precision Score | Target Recall | F1 Score Profile |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet50 (Champion)** | **98.61%** | **98.67%** | **98.61%** | **98.60%** |
| EfficientNetB0 | 96.11% | 96.24% | 96.11% | 96.10% |
| DenseNet121 | 91.94% | 92.83% | 91.94% | 91.87% |
| MobileNetV2 | *Metric Cached* | *Metric Cached* | *Metric Cached* | *Metric Cached* |
| Custom CNN Baseline | *Metric Cached* | *Metric Cached* | *Metric Cached* | *Metric Cached* |

### Champion Model Analysis & Deployment

#### Why ResNet50 Won
The **ResNet50** architecture outperformed the alternative models, achieving a dominant **98.61% validation accuracy**. Its deep identity mapping backbones leverage residual skip-connections, which effectively mitigate vanishing gradient limitations across deep convolutional layers. This architectural advantage allows the network to extract both fine-grained surface variations and macro-structural anomalies simultaneously without suffering performance degradation.

#### Streamlit Cloud Deployment
The optimal ResNet50 engine weight portfolio was serialized and integrated into a real-time responsive Streamlit web application dashboard. This clean dashboard allows operators to drop raw product photos directly into the UI to retrieve instant defect category classifications, performance confidence readouts, and clear multi-class probability scores.

### Project Directory Structure



### Environment Setup & Installation

#### 1. Repository Instantiation
Clone this technical computer vision framework to your workspace:
```bash
git clone [https://github.com/workkrishnpatel/VisionInspect-AI.git](https://github.com/workkrishnpatel/VisionInspect-AI.git)
cd VisionInspect-AI
```

#### 2. Isolation Workspace Management

Build out and initialize an isolated virtual workspace environment to handle local dependency allocations cleanly:

```bash
python -m venv vision_env
source vision_env/bin/activate  # On Windows environments use: vision_env\Scripts\activate

```

#### 3. Dependency Ingestion

Ingest the deep learning, image manipulation, and application requirements:

```bash
pip install pandas numpy scikit-learn tensorflow opencv-python pillow streamlit matplotlib seaborn

```

#### 4. Running the Quality Platform

Boot up the Streamlit engine locally to interface with the predictive system web interface:

```bash
streamlit run app.py

```

### Future Scaling Path

* **Interpretability via Grad-CAM:** Integrate Gradient-weighted Class Activation Mapping to visually highlight exactly which pixel clusters triggered a defect classification.
* **Inference Speed Enhancements:** Optimize structural weight layers into ONNX or TensorRT runtimes to increase frame execution speeds.
* **Edge Deployment:** Containerize the underlying image pipeline using Docker for seamless integration on compact industrial equipment.

### Author Info

* **Author:** Krishn Patel
* **Institutional Affiliation:** Indian Institute of Technology Bombay (IIT Bombay)
* **Academic Track:** Master of Science (M.Sc.) in Mathematics
* **Core Specialization:** Advanced Topological Structures, Linear Algebra, Real Analysis, and Python Data Architectures
* **GitHub Profile:** [workkrishnpatel](https://www.google.com/search?q=https://github.com/workkrishnpatel)
* **Email Contact:** work.krishnpatel@gmail.com
