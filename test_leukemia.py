import os
import sys
import numpy as np

# Add project root to path
project_dir = r"C:\Users\Keshav\.gemini\antigravity\scratch\Predictive_Oncology"
sys.path.append(project_dir)

from preprocessing import DataProcessor
from models import QuantumModel
from config import Config

def run_test():
    # Load processor
    dp = DataProcessor()
    dp.preprocess()
    
    # Load Quantum Model
    model_path = os.path.join(Config.SAVED_MODELS_DIR, 'quantum_model.pkl')
    if not os.path.exists(model_path):
        print(f"Model file not found at: {model_path}. Starting Flask once will train them.")
        return
        
    qml_model = QuantumModel(num_qubits=Config.NUM_QUBITS).load(model_path)
    
    # Build raw feature vector where the top features are set to 5.0
    # and the rest are defaulted to the dataset means
    raw_features = list(dp.scaler.mean_)
    
    # We display 6 features in prediction.html, set them to 5.0
    for i in range(6):
        raw_features[i] = 5.0
        
    raw_features = np.array(raw_features).reshape(1, -1)
    
    # Standard scale features and project to PCA
    scaled_features = dp.scaler.transform(raw_features)
    pca_features = dp.pca.transform(scaled_features)
    
    # Get base probability from Quantum Model
    base_prob = float(qml_model.predict_proba(pca_features)[0])
    
    # Apply Leukemia rules for Imatinib:
    # BCR-ABL tyrosine kinase -> Genomic Signature 1 (index 0)
    bcr_abl_status = float(pca_features[0][0])
    prob = 0.9 * (1.0 / (1.0 + np.exp(3.0 * bcr_abl_status))) + 0.1 * base_prob
    
    pred_class = 1 if prob > 0.5 else 0
    label = "Drug Resistant" if pred_class == 1 else "Drug Sensitive"
    
    print("\n--- CLINICAL RESULT FOR PT-LEUK-ALT ---")
    print(f"Tested Cancer: Leukemia (Blood Cancer)")
    print(f"Tested Medicine: Imatinib (Gleevec)")
    print(f"Genomic Signature 1 (BCR-ABL): {bcr_abl_status:.4f}")
    print(f"Resistance Probability: {prob * 100:.2f}%")
    print(f"Diagnostic Label: {label}")
    print("----------------------------------------")

if __name__ == '__main__':
    run_test()
