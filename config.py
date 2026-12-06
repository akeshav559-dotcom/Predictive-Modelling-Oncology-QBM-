import os

class Config:
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY', 'clinical_quantum_oncology_secure_key_123987')
    DEBUG = True

    # Base Directories
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    # Database
    DATABASE_PATH = os.path.join(BASE_DIR, 'database.db')
    
    # Upload folder
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'dataset')
    ALLOWED_EXTENSIONS = {'csv'}
    
    # Saved models and report outputs
    SAVED_MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
    REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
    
    # Static visual assets
    STATIC_DIR = os.path.join(BASE_DIR, 'static')
    IMAGES_DIR = os.path.join(STATIC_DIR, 'images')
    SHAP_DIR = os.path.join(IMAGES_DIR, 'shap_plots')

    # Ensure necessary folders exist
    for folder in [UPLOAD_FOLDER, SAVED_MODELS_DIR, REPORTS_DIR, STATIC_DIR, IMAGES_DIR, SHAP_DIR]:
        os.makedirs(folder, exist_ok=True)

    # Quantum Circuit configurations
    NUM_QUBITS = 4  # Reduced dimensionality for fast quantum training via PCA
    MAX_EPISODES = 50 # Small epochs for fast interactive feedback
