# Installation & Setup Guide

This guide details the step-by-step installation and environment configuration for the **Oncology Predictive Diagnostics Portal** running Python 3.11 on Windows.

---

## 1. Prerequisites

Before installing, ensure your system has:
- **Python 3.11.x** (Ensure "Add Python to PATH" is checked during installation).
- **Git** (for version control, optional).
- **C++ Build Tools** (Required if compiling SHAP from source. Alternatively, the application falls back gracefully to a linear-algebra mathematical explainer if SHAP compilation fails).
  - On Windows, install the *Desktop development with C++* workload via the [Visual Studio Installer](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

---

## 2. Environment Setup

It is highly recommended to isolate the project dependencies within a virtual environment.

### Using Python Virtualenv (Standard)
1. Open PowerShell or Command Prompt in the project folder:
   ```powershell
   cd C:\Users\Keshav\.gemini\antigravity\scratch\Predictive_Oncology
   ```
2. Create a virtual environment named `venv`:
   ```powershell
   python -m venv venv
   ```
3. Activate the virtual environment:
   - **PowerShell**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Command Prompt**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```

### Using Anaconda (Alternative)
1. Open Anaconda Prompt.
2. Create a Python 3.11 environment:
   ```bash
   conda create -n oncology_qml python=3.11 -y
   ```
3. Activate the environment:
   ```bash
   conda activate oncology_qml
   ```

---

## 3. Dependency Installation

With your virtual environment activated, install the required packages:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Potential Dependency Resolutions
- **PennyLane & Qiskit Compatibility**: The `requirements.txt` specifies `pennylane-qiskit`. If you encounter aer simulator errors, ensure `qiskit-aer` is installed correctly:
  ```bash
  pip install qiskit-aer
  ```
- **TensorFlow on Windows CPU**: If TensorFlow warning messages regarding AVX2/FMA instructions clutter the console, they can be muted in `config.py` by adding:
  ```python
  import os
  os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
  ```

---

## 4. First-Time Initialization

Initialize the database schema and generate the default oncology dataset:

```bash
python init_db.py
```

This command will:
1. Connect to the SQLite engine.
2. Generate the SQLite file `database.db` inside the project root.
3. Build the four required tables (`users`, `patients`, `predictions`, `uploaded_datasets`).
4. Generate the default cancer dataset (`dataset/default_oncology.csv`) using Scikit-learn's Wisconsin Breast Cancer dataset, mapping malignant tumor instances to "Resistant" drug signatures, and benign cases to "Sensitive" signatures.

---

## 5. Verification

Verify that all systems are functional:

```bash
python verify_pipeline.py
```

The validation suite runs quick 2-epoch fits on the classical neural network and PennyLane quantum variational circuit to confirm predictions, calculates SHAP feature contributions, and tests PDF creation. If it outputs `=== PIPELINE VERIFICATION COMPLETED SUCCESSFULLY ===`, your environment is fully ready.

---

## 6. Execution

Start the Flask development server:

```bash
python app.py
```

By default, Flask will train all four models (this takes ~10 seconds on startup due to the optimized 4-qubit PCA structure) and launch the web server.

Access the application in your browser at:
`http://127.0.0.1:5000`

Register a new researcher account, log in, view the benchmarks, input custom patient feature values, and download diagnostics reports.
