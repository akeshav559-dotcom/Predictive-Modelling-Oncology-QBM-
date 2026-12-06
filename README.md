# Predictive Modeling in Oncology Using Quantum Boltzmann Machines

A hybrid quantum-classical machine learning and clinical diagnostics platform designed for the rapid identification of therapeutic drug resistance signatures in oncology patient profiles.

This application integrates a **Quantum-Inspired Boltzmann Machine (QBM)** implemented in **PennyLane** and **Qiskit** alongside classical classifiers (Support Vector Machine, Random Forest, Feedforward Deep Neural Network) to analyze oncology genomic and clinical vectors.

---

## Technical Features

1. **User Authentication System**: Secure sign-up/login pipeline protecting patient diagnostic records in an SQLite database.
2. **Clinical Dataset Management**: Upload custom CSV datasets, validate feature constraints, and preview rows in a real-time clinical table.
3. **Data Preprocessing Pipeline**: Automated handling of missing values, label encoding, scaling, and PCA dimension reduction (to map classical features to quantum states/qubits).
4. **Variational Quantum Boltzmann Machine**: A parameterized quantum circuit implementing a Transverse-Field Ising Hamiltonian to classify signatures using quantum tunneling approximations.
5. **Explainable AI (XAI)**: SHAP-based feature contribution analysis mapping positive (increasing resistance risk) and negative (increasing sensitivity) feature influences.
6. **Clinical Diagnostics PDF Reports**: Medical-grade PDF report generation containing diagnostic metrics, patient profiles, SHAP explainability charts, and clinician sign-off blocks.
7. **Research Dashboard**: Aggregated patient and prediction statistics, multi-model ROC/PR curves, metric bar charts, and confusion matrices.

---

## Directory & File Structure

```text
Predictive_Oncology/
├── app.py                      # Flask Server Entry point
├── config.py                   # System Paths and QML Settings
├── requirements.txt            # Python Package Dependencies
├── schema.sql                  # SQLite Schema definitions
├── init_db.py                  # Database builder script
├── verify_pipeline.py          # Pipeline unit testing script
├── dataset/                    # Dataset directory
│   └── default_oncology.csv    # Generated sample oncology data
├── preprocessing/              # Preprocessing packages
│   ├── __init__.py
│   └── data_processor.py       # Data cleaning, scaling, and PCA
├── models/                     # ML Model wrappers
│   ├── __init__.py
│   ├── svm_model.py            # Support Vector Machine
│   ├── random_forest.py        # Random Forest with importance mapping
│   ├── deep_learning.py        # TensorFlow Keras DNN
│   └── quantum_model.py        # PennyLane + Qiskit QBM
├── utils/                      # Diagnostic utility packages
│   ├── __init__.py
│   ├── visualization.py        # Chart generation (ROC, PR, matrices)
│   ├── explainability.py       # SHAP / Fallback explainers
│   └── pdf_generator.py        # ReportLab PDF writer
├── static/                     # Web static assets
│   ├── css/
│   │   └── style.css           # Custom clinical layout CSS
│   ├── js/
│   │   └── main.js             # Loading overlays and notifications
│   └── images/                 # Metrics & SHAP plot outputs
├── templates/                  # Flask Jinja2 HTML templates
│   ├── layout.html
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── upload.html
│   ├── prediction.html
│   └── reports.html
└── saved_models/               # Trained models storage (.pkl, .h5, .keras)
```

---

## Quick Start

1. Install Python 3.11.
2. Clone/locate this project directory.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Initialize the database and default dataset:
   ```bash
   python init_db.py
   ```
5. Run verification tests:
   ```bash
   python verify_pipeline.py
   ```
6. Start the clinical Flask server:
   ```bash
   python app.py
   ```
7. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your web browser.
