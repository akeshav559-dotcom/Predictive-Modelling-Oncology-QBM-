import os
import sys

# Ensure project root is in python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from config import Config
from init_db import init_database
from preprocessing import DataProcessor, generate_default_dataset
from models import SVMModel, RandomForestModel, DeepLearningModel, QuantumModel
from utils import ExplainabilityManager, generate_patient_pdf_report, generate_and_save_all_plots

def run_verification():
    print("=== STARTING ONCOLOGY PREDICTIVE PORTAL PIPELINE VERIFICATION ===\n")
    
    # 1. Database Initialization
    print("[1/6] Initializing SQLite database...")
    init_database()
    if os.path.exists(Config.DATABASE_PATH):
         print(f"-> SUCCESS: Database file created at {Config.DATABASE_PATH}\n")
    else:
         print("-> FAILURE: Database file not found.\n")
         return False
         
    # 2. Dataset Generation
    print("[2/6] Generating default oncology clinical dataset...")
    csv_path = generate_default_dataset()
    if os.path.exists(csv_path):
         print(f"-> SUCCESS: CSV dataset generated at {csv_path}\n")
    else:
         print("-> FAILURE: Default dataset not generated.\n")
         return False

    # 3. Data Preprocessing
    print("[3/6] Running data scaling, split, and PCA...")
    dp = DataProcessor(csv_path)
    X_scaled, X_pca, y = dp.preprocess()
    splits = dp.split_data()
    print(f"-> SUCCESS: Preprocessed data shapes: X_scaled={X_scaled.shape}, X_pca={X_pca.shape}")
    print(f"-> Train/Test splits: X_train_c={splits['X_train_c'].shape}, X_test_q={splits['X_test_q'].shape}\n")

    # 4. Model Training (Quick Run)
    print("[4/6] Training all model wrappers (classical and quantum Boltzmann-inspired)...")
    try:
        # SVM
        print("   - Training Support Vector Machine...")
        svm = SVMModel().train(splits['X_train_c'], splits['y_train'])
        svm_metrics = svm.evaluate(splits['X_test_c'], splits['y_test'])
        print(f"     SVM Test Accuracy: {svm_metrics['accuracy']:.4f}")
        
        # RF
        print("   - Training Random Forest...")
        rf = RandomForestModel().train(splits['X_train_c'], splits['y_train'])
        rf_metrics = rf.evaluate(splits['X_test_c'], splits['y_test'])
        print(f"     Random Forest Test Accuracy: {rf_metrics['accuracy']:.4f}")
        
        # DL (2 epochs for fast check)
        print("   - Training Deep Learning Neural Network (2 epochs test)...")
        dl = DeepLearningModel(input_dim=splits['X_train_c'].shape[1])
        dl.train(splits['X_train_c'], splits['y_train'], epochs=2, batch_size=16, verbose=0)
        dl_metrics = dl.evaluate(splits['X_test_c'], splits['y_test'])
        print(f"     Deep Learning Test Accuracy: {dl_metrics['accuracy']:.4f}")
        
        # Quantum Model (2 epochs test)
        print("   - Training PennyLane Quantum Boltzmann Machine (2 epochs test)...")
        qml_model = QuantumModel(num_qubits=Config.NUM_QUBITS)
        qml_model.train(splits['X_train_q'], splits['y_train'], epochs=2, batch_size=16)
        qml_metrics = qml_model.evaluate(splits['X_test_q'], splits['y_test'])
        print(f"     Quantum Model Test Accuracy: {qml_metrics['accuracy']:.4f}\n")
        
    except Exception as e:
        print(f"-> FAILURE during model training or evaluation: {e}\n")
        import traceback
        traceback.print_exc()
        return False
        
    # 5. Explainability (SHAP/Fallback Check)
    print("[5/6] Generating Explainable AI (SHAP) patient contribution charts...")
    try:
        explainer = ExplainabilityManager(rf)
        test_patient_features = splits['X_test_c'][0]
        test_patient_id = "PT-TEST-99"
        
        shap_plot_relative = explainer.explain_patient(
            test_patient_features, 
            dp.feature_names, 
            test_patient_id
        )
        shap_abs_path = os.path.join(Config.STATIC_DIR, shap_plot_relative)
        if os.path.exists(shap_abs_path):
            print(f"-> SUCCESS: SHAP visualization saved to {shap_abs_path}\n")
        else:
            print(f"-> FAILURE: SHAP plot not saved.\n")
            return False
    except Exception as e:
        print(f"-> FAILURE during explainability generation: {e}\n")
        return False

    # 6. PDF Report Generation
    print("[6/6] Generating test patient clinical PDF report...")
    try:
        dummy_patient_data = {
            'patient_id': 'PT-TEST-99',
            'age': 45,
            'tumor_size': 3.12,
            'genomic_signature_1': 0.123,
            'genomic_signature_2': -0.456,
            'genomic_signature_3': 0.789,
            'genomic_signature_4': -0.012
        }
        dummy_prediction_data = {
            'patient_id': 'PT-TEST-99',
            'model_used': 'Quantum Model',
            'prediction_label': 'Drug Resistant',
            'probability': 0.843,
            'shap_plot_path': shap_plot_relative,
            'created_at': '2026-07-09 22:30:00'
        }
        
        # Aggregate evaluation metrics for display
        dummy_eval_metrics = {
            'SVM': {'accuracy': 0.95, 'precision': 0.94, 'recall': 0.96, 'f1': 0.95},
            'Random Forest': {'accuracy': 0.97, 'precision': 0.97, 'recall': 0.97, 'f1': 0.97},
            'Deep Learning': {'accuracy': 0.96, 'precision': 0.95, 'recall': 0.96, 'f1': 0.96},
            'Quantum Model': {'accuracy': 0.91, 'precision': 0.90, 'recall': 0.92, 'f1': 0.91}
        }
        
        pdf_path = generate_patient_pdf_report(
            dummy_patient_data, 
            dummy_prediction_data, 
            dummy_eval_metrics, 
            "report_verify_test.pdf"
        )
        if os.path.exists(pdf_path):
            print(f"-> SUCCESS: PDF report generated at {pdf_path}\n")
        else:
            print("-> FAILURE: PDF report file was not written.\n")
            return False
            
    except Exception as e:
        print(f"-> FAILURE during PDF report generation: {e}\n")
        return False
        
    print("=== PIPELINE VERIFICATION COMPLETED SUCCESSFULLY ===")
    return True

if __name__ == '__main__':
    success = run_verification()
    sys.exit(0 if success else 1)
