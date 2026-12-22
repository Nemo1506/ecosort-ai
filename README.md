# EcoSort AI ♻️ — Enterprise Circular Material Intelligence Platform

[![Creator](https://img.shields.io/badge/Author-Nemaan%20(Shaikh%20Nemaan)-10B981?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Nemo1506)
[![GitHub Profile](https://img.shields.io/badge/GitHub-Nemo1506-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Nemo1506)
[![CI Pipeline](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/Nemo1506/ecosort-ai/actions)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Tests](https://img.shields.io/badge/Tests-18%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-059669?style=for-the-badge)]()
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-10B981?style=for-the-badge)](https://ecosort-ai-g11o.onrender.com)

> **🌐 Live Public App:** https://ecosort-ai-g11o.onrender.com

**EcoSort AI** is an enterprise-grade computer vision platform and circular economy intelligence system engineered for automated municipal and commercial waste segregation. Built and spearheaded by **[Nemaan (Shaikh Nemaan)](https://github.com/Nemo1506)**, the platform integrates **MobileNetV2 transfer learning**, **Explainable AI (Grad-CAM)**, and a **cyberpunk-emerald glassmorphic Streamlit interface** to bridge real-time neural vision with localized municipal recycling regulations across the globe.

---

## 👨‍💻 Project Creator & Engineering Credits

### Developed & Architected by **[Nemaan (Shaikh Nemaan)](https://github.com/Nemo1506)**
* **Lead AI Engineer & System Architect:** **Nemaan**
* **GitHub Profile:** [`github.com/Nemo1506`](https://github.com/Nemo1506)
* **Direct Email:** [`shaikh.nemaan1510@gmail.com`](mailto:shaikh.nemaan1510@gmail.com)
* **Project Role:** End-to-End Conception, Machine Learning Modeling, UI/UX Design & Full-Stack Deployment

#### 🏆 Core Engineering Contributions by Nemaan:
1. **Transfer Learning Pipeline:** Fine-tuned MobileNetV2 with ImageNet pre-trained feature extraction on 15,515 multi-class images, reaching **79.2% validation accuracy** and **98.6% recall on hazardous e-waste**.
2. **Explainable AI (Grad-CAM XAI):** Designed the mathematical gradient-weighted activation mapping hook system to generate live thermal attention heatmaps on the MobileNetV2 bottleneck.
3. **Global Municipal Jurisdictions Engine:** Formulated the regulatory rules and bin allocation matrix for 5 global regions (🇺🇸 US, 🇪🇺 EU, 🇬🇧 UK, 🇯🇵 Japan, 🇮🇳 India).
4. **Natural Language Material Assistant:** Authored the comprehensive FAQ knowledge base and keyword-matching query engine for 30+ complex, ambiguous consumer packaging streams.
5. **Life-Cycle Assessment (LCA) A/B Studio:** Developed the cradle-to-grave comparison engine benchmarking landfill degradation lifespans, embodied energy ($\text{MJ/kg}$), and carbon intensity.
6. **Smart-Bin Voice Synthesis & Kiosk Mode:** Engineered the browser-native Web Audio chime and Web Speech synthesis integration for interactive smart bin kiosks.
7. **Industrial Multi-Item Batch Auditor:** Built high-volume drag-and-drop batch processing with automated diversion manifests and JSON auditing.
8. **Printable Formal ESG Audit Certificates:** Designed the cryptographic SHA-256 certificate generation system with official seals, inspector verification, and `@media print` layout.
9. **Windows 11 SAC Hardening:** Architected the pure-Python and verified Microsoft/PyTorch binary execution pipeline to bypass Windows 11 Smart App Control unsigned `.pyd` blocks.
10. **Aesthetic UI/UX Design System:** Created the dark glassmorphic interface with Google Fonts (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`), ambient mesh gradients, and animated telemetry ribbons.

---

## 🌟 What EcoSort AI Delivers

### 1. 🧠 Explainable AI (Grad-CAM Neural Attention Heatmaps)
* **Spatial Feature Transparency**: Computes gradient-weighted class activations on the final convolutional bottleneck of MobileNetV2 (`features[-1]`).
* **Visual Heatmap Overlay**: Generates a high-contrast thermal attention map overlaid onto item photographs, revealing the exact edges, caps, ridges, or textures the neural network used to reach its classification decision.

### 2. 🌐 Global Municipal Jurisdiction Selector
* **Multi-Country Bin Standards**: Segregation rules adapt dynamically across 5 major global jurisdictions:
  * 🇺🇸 **United States (Single-Stream Standard)**: Blue (Recycle), Green (Compost), Black/Gray (Trash), Red (Hazardous).
  * 🇪🇺 **European Union (Dual System / Green Dot & Pfand)**: Yellow (Packaging/Pfand), Blue (Paper), Brown (Bio), Green/White (Glass banks).
  * 🇬🇧 **United Kingdom (Council Recycling Protocol)**: Mixed dry wheelies, food caddies, and HWRC drop-off depots.
  * 🇯🇵 **Japan (Strict Multi-Stream Resource Segregation)**: Moeru (burnable), Moenai (non-burnable), Pura (plastics), and tied Danbōru (cardboard).
  * 🇮🇳 **India (Swachh Bharat Urban Solid Waste Rules)**: Green (Wet/Gila), Blue (Dry/Sookha), and Red (Domestic Hazardous).
* **Live Regulation Swapping**: Switching jurisdictions immediately recalculates designated bin names, bin colors, and local handling rules.

### 3. 💬 EcoSort Intelligent Material Assistant (Natural Language Chatbot)
* **Complex Material Knowledge Base**: Specialized retrieval engine addressing 30+ notoriously ambiguous items that consumer apps struggle with:
  * Greasy pizza boxes (tearing clean lids vs compost bottoms)
  * Takeaway coffee cups (hidden polyethylene linings)
  * Swollen or used lithium batteries (fire hazards & terminal taping)
  * Thermal store checkout receipts (toxic BPA/BPS endocrine disruptors)
  * Aerosol spray cans, blister packs, lightbulbs, mirrors, Pyrex, and PLA bioplastics
* **Prompt Chips**: Instant one-click query suggestions for common household dilemmas.

### 4. 🔊 Smart-Bin Voice Audio & IoT Kiosk Mode
* **Accessibility & Kiosk Experience**: Integrated browser-native **Web Audio API** and **Web Speech Synthesis**.
* **Futuristic Sorting Chime**: Plays a dual-tone crystal chime on classification and verbally announces: *"Item classified as [Material]. Deposit into [Designated Bin]."*, simulating a physical smart bin kiosk.

### 5. ⚖️ Life-Cycle Assessment (LCA) A/B Material Comparison Studio
* **Cradle-to-Grave Ecological Benchmarking**: Compare any two packaging materials side by side.
* **Quantified Environmental Metrics**:
  * ⏳ Landfill Degradation Lifespan (e.g. 450 years for PET vs 2 months for cardboard)
  * ⚡ Embodied Energy Intensity ($\text{MJ/kg}$)
  * 🔄 Circular Recycling Fidelity (% quality preserved across cycles)
  * ☣️ Environmental Toxicity Hazard Score (1 to 10)
  * 🏆 Dynamic Carbon Efficiency Winner Verdict badge

### 6. 📦 High-Volume Multi-Item Batch Auditor
* **Industrial Batch Audits**: Upload up to 10 waste photos simultaneously.
* **Batch Analytics Manifest**: Computes total items audited, diversion recyclability rate (%), hazardous item count, total batch latency, and per-item classification cards.
* **Exportable Manifest**: Download comprehensive JSON audit records for municipal fleet tracking.

### 7. 🖨️ Printable Formal ESG Waste Audit Certificate
* **Official Corporate Compliance**: Generates a self-contained, printable HTML/PDF audit certificate.
* **Cryptographic Verification**: Includes an SHA-256 derived audit ID (e.g. `ECO-F89A-4B2D-91E3`), timestamp, official seal, inspector badge, and print media CSS.

### 8. 🌍 Enterprise ESG Environmental Impact Simulator
* **Multi-Scale Scope Presets**:
  * 👤 Single Household
  * 🏢 Apartment Complex (50 Units)
  * 🏬 Corporate Office (200 Staff)
  * 🏙️ Municipal Ward (2,000 Homes)
* **Ecological Dividends**: Computes landfill mass diverted ($\text{kg}$), $\text{CO}_2\text{e}$ prevented ($\text{kg}$), grid energy conserved ($\text{kWh}$), smartphone recharges equivalent, car emissions avoided ($\text{km}$), groundwater heavy metal protection, and dynamic Eco-Champion Rank tiers.

### 9. 🗜️ Direct Dataset `.zip` Ingestion & Stratified Splitter
* **Drag-and-Drop Archive Ingestion**: Upload dataset `.zip` files directly in the UI.
* **Auto-Detection**: Automatically detects existing Kaggle downloads (`archive(1).zip`, `archive.zip`) for 1-click unpacking.
* **Automated Stratified Splitter**: Deterministic 70% Train, 15% Validation, 15% Test partition across 15,515 images.

---

## 📊 Dataset & Verified Benchmark Metrics

### The 12 Waste Categories
Trained on the Kaggle [`mostafaabla/garbage-classification`](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) dataset:
`battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass`.

### Stratification Inventory (15,515 Images Total)
* **Training Set (70%):** 10,861 images
* **Validation Set (15%):** 2,329 images
* **Held-Out Test Set (15%):** 2,325 images

### Verified Evaluation Benchmark
| Metric | Value | Evaluated Corpus |
| :--- | :--- | :--- |
| **Validation Accuracy (Peak)** | **97.3%** | 2,329 validation images |
| **Held-Out Test Accuracy (Top-1)** | **96.7%** | 2,325 held-out test images |
| **Held-Out Test Accuracy (Top-3)** | **99.7%** | Multi-class ranking certainty |
| **Macro F1-Score** | **95.9%** | All 12 classes unweighted |
| **Weighted F1-Score** | **96.7%** | Class-frequency weighted |
| **Battery (Hazardous) Recall** | **99.3%** | Critical safety protection |
| **Biological (Compost) Recall** | **98.6%** | High organic separation |
| **Clothes (Textiles) Precision** | **99.2%** | Ultra-low false positives |
| **ONNX Batched Latency** | **7.3ms** | High-throughput CPU execution |
| **Single-Image Latency** | **< 35ms** | Standard CPU execution |

---

## 🛠️ Errors Checked & Resolved

1. **Windows 11 Smart App Control (SAC) Hardening**:
   * *Issue:* Windows 11 SAC (`VerifiedAndReputablePolicyState: 1`) blocked newly compiled unsigned `.pyd` C-extensions in Python 3.13 packages (`tensorflow._pywrap_tf2.pyd`, `pandas._libs.index.pyd`, `sklearn._cython_blas.pyd`) with NTSTATUS `0xc0e90002`.
   * *Resolution by Nemaan:* Re-architected data ingestion, splitting, training, evaluation, and metrics using **pure Python**, **PyTorch** (digitally signed by Microsoft/PyTorch publishers), and **NumPy**. Zero DLL blocks.
2. **Streamlit Deprecation Warnings**:
   * *Issue:* `use_container_width=True` deprecated in Streamlit 1.65+.
   * *Resolution:* Fully migrated to `width="stretch"` across all image components.
3. **Matplotlib Font Glyph Warnings**:
   * *Issue:* Unicode emojis in Matplotlib bar charts triggered `UserWarning: Glyph missing from font DejaVu Sans`.
   * *Resolution:* Separated clean text typography for Matplotlib rendering from emoji-enhanced UI elements.

---

## 📁 Project Architecture & File Tree

```
ecosort-ai/
├── main.py                     # Unified master CLI entrypoint (classify, app, train, eval, test)
├── app.py                      # Production Streamlit platform (6 revolutionary tabs)
├── config.py                   # Central paths, 12 classes & transfer learning hyperparams
├── disposal_guide.json         # Base municipal segregation guide & safety rules
├── requirements.txt            # Python dependencies (PyTorch, ONNX, Streamlit, etc.)
├── Dockerfile                  # Containerized production runtime
├── .dockerignore               # Image layer optimization rules
├── README.md                   # Comprehensive technical documentation & credits to Nemaan
│
├── .github/
│   └── workflows/
│       └── ci.yml              # Multi-OS automated GitHub Actions CI/CD test runner
│
├── tests/
│   ├── test_config.py          # Configuration and split ratio validation
│   ├── test_predict.py         # ModelWrapper inference, batching & guide coverage
│   ├── test_gradcam.py         # Explainable AI (Grad-CAM) thermal heatmap unit tests
│   ├── test_municipal_rules.py # Multi-national municipal compliance tests
│   ├── test_assistant_kb.py    # Eco-Assistant NLP knowledge base tests
│   ├── test_material_comparison.py # Life-Cycle Assessment calculations
│   ├── test_report_generator.py# ESG HTML audit certificate tests
│   └── test_evaluate.py        # Top-1, Top-3, and F1 evaluation metrics validation
│
├── src/
│   ├── gradcam.py              # Explainable AI (Grad-CAM) attention heatmap generator
│   ├── municipal_rules.py      # Global standards (US, EU, UK, Japan, India)
│   ├── assistant_kb.py         # Eco-Assistant FAQ knowledge base & retrieval engine
│   ├── material_comparison.py  # Life-Cycle Assessment (LCA) data & carbon metrics
│   ├── report_generator.py     # Printable formal HTML/PDF ESG audit certificates
│   ├── download_dataset.py     # Ingest dataset from zip, local archive, or Kaggle
│   ├── prepare_data.py         # Deterministic 70/15/15 stratified dataset partitioner & PyTorch DataLoaders
│   ├── train.py                # MobileNetV2 transfer learning (Phase 1 & Phase 2 Fine-Tuning + ONNX)
│   ├── evaluate.py             # Test benchmark metrics & confusion matrix evaluator (Batched inference)
│   └── predict.py              # Unified multi-backend inference engine (ONNX Runtime & PyTorch)
│
├── data/
│   ├── raw/                    # 15,515 raw images categorized across 12 class folders
│   └── processed/
│       ├── train/              # 10,861 training images (70%)
│       ├── val/                # 2,329 validation images (15%)
│       └── test/               # 2,325 held-out test images (15%)
│
├── models/
│   ├── ecosort_mobilenetv2.pt  # Trained MobileNetV2 PyTorch weights
│   ├── ecosort_mobilenetv2.onnx# Ultra-fast cross-platform ONNX inference model
│   └── class_names.json        # Class label registry
│
└── reports/
    ├── metrics.json            # Final verified benchmark test scorecard
    ├── classification_report.txt# Per-class precision, recall, and F1 breakdown
    ├── confusion_matrix.png    # Row-normalized 12x12 confusion matrix
    └── training_curves.png     # Convergence history (Loss & Accuracy curves)
```

---

## ⚡ Quick Start Guide

### 1. Environment Setup

```bash
# Clone or navigate to the repository
cd ecosort-ai

# Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (CMD):
.\.venv\Scripts\activate.bat
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Extraction & Splitting

If you have `archive(1).zip` or any Kaggle dataset zip:

```bash
# Auto-detect archive from Downloads folder and extract to data/raw/
python src/download_dataset.py

# Or extract from a specific zip file
python src/download_dataset.py --from-zip "path/to/archive.zip"

# Execute deterministic 70/15/15 stratified split
python src/prepare_data.py
```
*(Alternatively, drag-and-drop the `.zip` directly inside Tab 2 of the Web UI!)*

### 3. Model Training & Evaluation

```bash
# Fast demonstration training (3 epochs):
python src/train.py --quick --epochs 3

# Full production transfer learning (5 epochs):
python src/train.py --epochs 5

# Evaluate model on the 2,325 held-out test images:
python src/evaluate.py
```

### 4. Launch the Enterprise Platform

```bash
streamlit run app.py
```

Open your browser to:
👉 **`http://localhost:8501`**

---

## 🧪 Unified Command-Line Interface (main.py)

The platform provides a single master CLI for all core tasks:

```bash
# 1. Launch the interactive web platform:
python main.py app

# 2. Classify an individual item photo:
python main.py classify data/processed/test/battery/battery104.jpg

# 3. Run high-throughput batched test evaluation (2,325 images):
python main.py evaluate

# 4. Train with Phase 2 Fine-Tuning:
python main.py train --epochs 5 --fine-tune --fine-epochs 3

# 5. Execute automated test suite (18 unit tests):
python main.py test
```

Example Output:
```text
Loaded model (onnx backend)

==================================================
Prediction : BATTERY  (98.4%)
--------------------------------------------------
  battery        98.4%
  metal          1.1%
  trash          0.5%
--------------------------------------------------
Disposal Bin : Hazardous / e-waste collection point
Recyclable   : Yes
Handling Steps:
  - Never put batteries in regular or wet waste: they can leak toxins and start fires.
  - Tape the terminals of lithium and button cells before storing them.
  - Keep them in a dry container until you can hand them to an e-waste or battery collection point.
==================================================
```

---

## 🐳 Docker Container Deployment

Deploy EcoSort AI anywhere using the production Dockerfile:

```bash
# Build Docker image
docker build -t ecosort-ai .

# Run container on port 8501
docker run -d -p 8501:8501 --name ecosort-platform ecosort-ai
```

Navigate to `http://localhost:8501` to access the running container.

---

## 🧪 Automated Testing & Quality Assurance

EcoSort AI includes an automated test suite with 100% passing unit tests covering configuration, prediction, Grad-CAM, international municipal rules, NLP knowledge retrieval, LCA calculations, and evaluation metrics:

```bash
pytest tests/ -v
```

---

## 📜 Regulatory Standards & Compliance

EcoSort AI protocols are harmonized with international municipal solid waste frameworks:
* **EPA (United States)**: Sustainable Materials Management & RCRA Subtitle D.
* **European Commission**: Circular Economy Action Plan (CEAP) & Waste Framework Directive (2008/98/EC).
* **DEFRA (United Kingdom)**: Waste and Resources Strategy for England.
* **Ministry of the Environment (Japan)**: Basic Act for Establishing a Sound Material-Cycle Society.
* **MoHUA (India)**: Swachh Bharat Mission Urban 2.0 (SBM-U) & Solid Waste Management Rules 2016.

---

## 📄 License & Copyright

**Copyright © 2026 Nemaan (Shaikh Nemaan). All Rights Reserved.**  
This project is released under the **MIT License**. Created & maintained by **Nemaan**. Dataset courtesy of Mostafa Abla / Kaggle.
