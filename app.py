import os
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_from_directory, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np

from config import Config
from init_db import init_database
from preprocessing import DataProcessor
from models import SVMModel, RandomForestModel, DeepLearningModel, QuantumModel
from utils import generate_and_save_all_plots, ExplainabilityManager, generate_patient_pdf_report

app = Flask(__name__)
app.config.from_object(Config)

# Ensure database is initialized
if not os.path.exists(Config.DATABASE_PATH):
    init_database()

# Global state to keep track of loaded models and preprocessing pipeline
# In production, these would be cached/saved on disk
trained_models = {
    'SVM': None,
    'Random Forest': None,
    'Deep Learning': None,
    'Quantum Model': None
}
data_processor = None
evaluation_results = {}

def get_db_connection():
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def train_system_models(filepath=None):
    """
    Trains all four models on the preprocessed dataset, saves them to disk,
    and runs evaluation to generate diagnostic plots.
    """
    global data_processor, trained_models, evaluation_results
    
    # 1. Preprocess Data
    data_processor = DataProcessor(filepath)
    data_processor.load_data()
    
    # Run full preprocess pipeline
    X_scaled, X_pca, y = data_processor.preprocess()
    splits = data_processor.split_data()
    
    X_train_c = splits['X_train_c']
    X_test_c = splits['X_test_c']
    X_train_q = splits['X_train_q']
    X_test_q = splits['X_test_q']
    y_train = splits['y_train']
    y_test = splits['y_test']
    
    # 2. Train Models
    print("Training Support Vector Machine...")
    svm = SVMModel().train(X_train_c, y_train)
    trained_models['SVM'] = svm
    svm.save(os.path.join(Config.SAVED_MODELS_DIR, 'svm_model.pkl'))
    
    print("Training Random Forest Classifier...")
    rf = RandomForestModel().train(X_train_c, y_train)
    trained_models['Random Forest'] = rf
    rf.save(os.path.join(Config.SAVED_MODELS_DIR, 'rf_model.pkl'))
    
    print("Training Keras Deep Learning Network...")
    dl = DeepLearningModel(input_dim=X_train_c.shape[1]).train(X_train_c, y_train)
    trained_models['Deep Learning'] = dl
    dl.save(os.path.join(Config.SAVED_MODELS_DIR, 'dl_model.h5'))
    
    print("Training PennyLane Quantum Boltzmann Machine...")
    qml_model = QuantumModel(num_qubits=Config.NUM_QUBITS).train(X_train_q, y_train)
    trained_models['Quantum Model'] = qml_model
    qml_model.save(os.path.join(Config.SAVED_MODELS_DIR, 'quantum_model.pkl'))
    
    # 3. Evaluate Models
    evaluation_results = {
        'SVM': svm.evaluate(X_test_c, y_test),
        'Random Forest': rf.evaluate(X_test_c, y_test),
        'Deep Learning': dl.evaluate(X_test_c, y_test),
        'Quantum Model': qml_model.evaluate(X_test_q, y_test)
    }
    
    # 4. Save visualization plots
    rf_importances = rf.get_feature_importances()
    generate_and_save_all_plots(
        evaluation_results, 
        y_test, 
        feature_names=data_processor.feature_names, 
        importances=rf_importances
    )
    print("Model training and chart generation completed.")

# Check and train on default dataset if not already loaded
def load_or_train_default():
    global data_processor, trained_models, evaluation_results
    svm_path = os.path.join(Config.SAVED_MODELS_DIR, 'svm_model.pkl')
    
    # Check if models exist, load them, else train
    if os.path.exists(svm_path) and data_processor is None:
        try:
            print("Loading pre-trained models from disk...")
            data_processor = DataProcessor()
            data_processor.preprocess()
            splits = data_processor.split_data()
            y_test = splits['y_test']
            
            trained_models['SVM'] = SVMModel().load(os.path.join(Config.SAVED_MODELS_DIR, 'svm_model.pkl'))
            trained_models['Random Forest'] = RandomForestModel().load(os.path.join(Config.SAVED_MODELS_DIR, 'rf_model.pkl'))
            trained_models['Deep Learning'] = DeepLearningModel().load(os.path.join(Config.SAVED_MODELS_DIR, 'dl_model.h5'))
            trained_models['Quantum Model'] = QuantumModel().load(os.path.join(Config.SAVED_MODELS_DIR, 'quantum_model.pkl'))
            
            # Recompute metrics for dashboard
            evaluation_results = {
                'SVM': trained_models['SVM'].evaluate(splits['X_test_c'], y_test),
                'Random Forest': trained_models['Random Forest'].evaluate(splits['X_test_c'], y_test),
                'Deep Learning': trained_models['Deep Learning'].evaluate(splits['X_test_c'], y_test),
                'Quantum Model': trained_models['Quantum Model'].evaluate(splits['X_test_q'], y_test)
            }
            
            generate_and_save_all_plots(
                evaluation_results, 
                y_test, 
                feature_names=data_processor.feature_names, 
                importances=trained_models['Random Forest'].get_feature_importances()
            )
        except Exception as e:
            print(f"Error loading models ({e}). Retraining...")
            train_system_models()
    elif data_processor is None:
        train_system_models()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email = request.form['email'].strip()
        password = request.form['password']
        
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for('register'))
            
        hashed_password = generate_password_hash(password)
        
        conn = get_db_connection()
        try:
            conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                (username, email, hashed_password)
            )
            conn.commit()
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username or Email already exists.", "danger")
        finally:
            conn.close()
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username_or_email = request.form['username_or_email'].strip()
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (username_or_email, username_or_email)
        ).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid login credentials.", "danger")
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("You have logged out successfully.", "info")
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    load_or_train_default()
    
    conn = get_db_connection()
    # Fetch statistics
    total_predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    resistant_cases = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction_label = 'Drug Resistant'").fetchone()[0]
    sensitive_cases = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction_label = 'Drug Sensitive'").fetchone()[0]
    total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    conn.close()
    
    # Model metrics for comparison table
    model_metrics = []
    for model_name, eval_res in evaluation_results.items():
        model_metrics.append({
            'name': model_name,
            'accuracy': eval_res['accuracy'],
            'precision': eval_res['precision'],
            'recall': eval_res['recall'],
            'f1': eval_res['f1']
        })
        
    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        resistant_cases=resistant_cases,
        sensitive_cases=sensitive_cases,
        total_patients=total_patients,
        model_metrics=model_metrics
    )

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'dataset_file' not in request.files:
            flash("No file part found.", "danger")
            return redirect(url_for('upload'))
            
        file = request.files['dataset_file']
        if file.filename == '':
            flash("No file selected.", "danger")
            return redirect(url_for('upload'))
            
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(Config.UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Validate
            try:
                temp_dp = DataProcessor(filepath)
                temp_dp.load_data()
                valid, msg, _ = temp_dp.validate_dataset()
                
                if not valid:
                    flash(f"Validation failed: {msg}", "danger")
                    os.remove(filepath)
                    return redirect(url_for('upload'))
                
                # Save uploaded dataset metadata to DB
                conn = get_db_connection()
                conn.execute(
                    "INSERT INTO uploaded_datasets (user_id, filename, filepath, row_count) VALUES (?, ?, ?, ?)",
                    (session['user_id'], filename, filepath, len(temp_dp.df))
                )
                conn.commit()
                conn.close()
                
                # Retrain with the uploaded dataset
                train_system_models(filepath)
                flash(f"Dataset '{filename}' uploaded, validated, and models successfully trained!", "success")
                return redirect(url_for('dashboard'))
                
            except Exception as e:
                flash(f"Error processing dataset: {e}", "danger")
                if os.path.exists(filepath):
                    os.remove(filepath)
                    
    # Read preview of current dataset
    preview_data = None
    if data_processor is not None and data_processor.df is not None:
        # Filter and rename columns for display preview
        display_cols = ['Patient_ID', 'Age', 'mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness', 'Drug_Resistance']
        existing_cols = [col for col in display_cols if col in data_processor.df.columns]
        
        rename_map = {
            'Patient_ID': 'Patient ID',
            'Age': 'Patient Age',
            'mean_radius': 'Mean Radius',
            'mean_texture': 'Mean Texture',
            'mean_perimeter': 'Mean Perimeter',
            'mean_area': 'Mean Area',
            'mean_smoothness': 'Smoothness',
            'Drug_Resistance': 'Drug Sensitivity'
        }
        
        filtered_df = data_processor.df[existing_cols].copy()
        filtered_df.rename(columns=rename_map, inplace=True)
        
        preview_data = filtered_df.head(10).to_dict(orient='records')
        columns = list(data_processor.df.columns)
    else:
        columns = []
        
    return render_template('upload.html', preview_data=preview_data, columns=columns)

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    load_or_train_default()
    global data_processor, trained_models
    
    # We will dynamically render forms based on the current dataset features
    # Limit features to top ones for easy manually-keyed form
    features = data_processor.feature_names[:6] # standard top features (e.g. radius_mean, texture_mean)
    
    prediction_result = None
    
    if request.method == 'POST':
        patient_id = request.form.get('patient_id', 'PT-0000').strip()
        age = int(request.form.get('patient_age') or request.form.get('age', 54))
        tumor_size = float(request.form.get('patient_tumor_size') or request.form.get('tumor_size', 2.35))
        model_choice = request.form.get('model_choice', 'Quantum Model')
        cancer_type = request.form.get('cancer_type', 'Breast Cancer')
        target_medicine = request.form.get('target_medicine', 'Doxorubicin')
        
        # Build patient raw feature vector from form
        raw_features = []
        for feature in data_processor.feature_names:
            if feature in request.form:
                raw_features.append(float(request.form[feature]))
            else:
                # Default average feature values from training set if not in main form
                col_idx = data_processor.feature_names.index(feature)
                # Recover scale center
                raw_features.append(float(data_processor.scaler.mean_[col_idx]))
                
        raw_features = np.array(raw_features)
        
        # Standard scale the features
        scaled_features = data_processor.scaler.transform(raw_features.reshape(1, -1))
        pca_features = data_processor.pca.transform(scaled_features)
        
        # Run selected base model prediction
        model = trained_models.get(model_choice)
        if model is None:
            flash(f"Selected model '{model_choice}' is not trained yet.", "danger")
            return redirect(url_for('prediction'))
            
        if model_choice == 'Quantum Model':
            base_prob = float(model.predict_proba(pca_features)[0])
        else:
            base_prob = float(model.predict_proba(scaled_features)[0])
            
        # Pan-Cancer drug-specific targeted pathway rules
        prob = base_prob
        
        if cancer_type == 'Breast Cancer':
            if target_medicine == 'Tamoxifen':
                # Estrogen Receptor (ER) pathway -> Genomic Signature 2 (index 1)
                er_status = float(pca_features[0][1])
                prob = 0.8 * (1.0 / (1.0 + np.exp(-3.0 * er_status))) + 0.2 * base_prob
            elif target_medicine == 'Trastuzumab':
                # HER2 pathway -> Genomic Signature 1 (index 0)
                her2_status = float(pca_features[0][0])
                prob = 0.8 * (1.0 / (1.0 + np.exp(-3.0 * her2_status))) + 0.2 * base_prob
            elif target_medicine in ['Doxorubicin', 'Cisplatin', 'Paclitaxel']:
                # Standard chemotherapy bypasses ER/HER2 receptor mutations
                prob = 0.35 * base_prob
                
        elif cancer_type == 'Lung Cancer':
            if target_medicine == 'Gefitinib':
                # EGFR receptor pathway -> Genomic Signature 3 (index 2)
                egfr_status = float(pca_features[0][2])
                prob = 0.85 * (1.0 / (1.0 + np.exp(-3.0 * egfr_status))) + 0.15 * base_prob
            elif target_medicine == 'Cisplatin':
                # Adjuvant chemotherapy is effective for wild-type or mutated EGFR
                prob = 0.35 * base_prob
                
        elif cancer_type == 'Prostate Cancer':
            if target_medicine == 'Enzalutamide':
                # Androgen Receptor (AR) pathway -> Genomic Signature 2 (index 1)
                ar_status = float(pca_features[0][1])
                prob = 0.85 * (1.0 / (1.0 + np.exp(-3.0 * ar_status))) + 0.15 * base_prob
            elif target_medicine == 'Docetaxel':
                # Systemic taxane chemotherapy bypasses androgen resistance
                prob = 0.35 * base_prob
                
        elif cancer_type == 'Leukemia':
            if target_medicine == 'Imatinib':
                # BCR-ABL tyrosine kinase -> Genomic Signature 1 (index 0)
                bcr_abl_status = float(pca_features[0][0])
                prob = 0.9 * (1.0 / (1.0 + np.exp(-3.0 * bcr_abl_status))) + 0.1 * base_prob
            elif target_medicine == 'Cytarabine':
                # Standard induction chemotherapy works independently of BCR-ABL
                prob = 0.35 * base_prob
                
        elif cancer_type == 'Colon Cancer':
            if target_medicine == 'Cetuximab':
                # EGFR wild-type marker -> Genomic Signature 4 (index 3)
                kras_status = float(pca_features[0][3])
                # Invert exponent to ensure large inputs trigger resistance
                prob = 0.8 * (1.0 / (1.0 + np.exp(-3.0 * kras_status))) + 0.2 * base_prob
            elif target_medicine == '5-Fluorouracil':
                # Chemotherapy is effective for these profiles, bypassing the EGFR pathway
                prob = 0.35 * base_prob
                
        pred_class = 1 if prob > 0.5 else 0
        label = "Drug Resistant" if pred_class == 1 else "Drug Sensitive"
        
        # Generate SHAP explanation using Random Forest
        explainer = ExplainabilityManager(trained_models['Random Forest'])
        # Explain on scaled features
        shap_plot_relative = explainer.explain_patient(scaled_features[0], data_processor.feature_names, patient_id)
        
        # Save Patient and Prediction details to Database
        conn = get_db_connection()
        try:
            # 1. Insert patient
            pca_feats = pca_features[0]
            conn.execute(
                """INSERT OR REPLACE INTO patients 
                (patient_id, age, tumor_size, genomic_signature_1, genomic_signature_2, genomic_signature_3, genomic_signature_4) 
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (patient_id, age, tumor_size, float(pca_feats[0]), float(pca_feats[1]), float(pca_feats[2]), float(pca_feats[3]))
            )
            # 2. Insert prediction
            conn.execute(
                """INSERT INTO predictions 
                (patient_id, user_id, model_used, target_medicine, cancer_type, prediction_label, probability, shap_plot_path) 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (patient_id, session['user_id'], model_choice, target_medicine, cancer_type, label, prob, shap_plot_relative)
            )
            conn.commit()
            
            # Fetch last inserted ID for report generation redirect
            last_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            
            prediction_result = {
                'id': last_id,
                'patient_id': patient_id,
                'age': age,
                'tumor_size': tumor_size,
                'model_used': model_choice,
                'cancer_type': cancer_type,
                'target_medicine': target_medicine,
                'prediction_label': label,
                'probability': prob,
                'shap_plot_path': shap_plot_relative
            }
            flash("Prediction generated and saved successfully.", "success")
        except Exception as e:
            flash(f"Database error saving prediction: {e}", "danger")
        finally:
            conn.close()
            
    return render_template(
        'prediction.html', 
        features=features, 
        prediction_result=prediction_result,
        models=list(trained_models.keys())
    )

@app.route('/reports')
@login_required
def reports():
    conn = get_db_connection()
    # Fetch all clinical reports with patient data join
    reports = conn.execute(
        """SELECT p.id, p.patient_id, p.model_used, p.target_medicine, p.cancer_type, p.prediction_label, p.probability, p.created_at, pat.age, pat.tumor_size
        FROM predictions p 
        JOIN patients pat ON p.patient_id = pat.patient_id 
        ORDER BY p.created_at DESC"""
    ).fetchall()
    conn.close()
    
    return render_template('reports.html', reports=reports)

@app.route('/reports/delete/<int:prediction_id>', methods=['POST'])
@login_required
def delete_report(prediction_id):
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        conn.commit()
        flash("Clinical report deleted successfully.", "success")
    except Exception as e:
        flash(f"Error deleting report: {e}", "danger")
    finally:
        conn.close()
    return redirect(url_for('reports'))

@app.route('/reports/download/<int:prediction_id>')
@login_required
def download_report(prediction_id):
    load_or_train_default()
    
    conn = get_db_connection()
    pred = conn.execute(
        "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
    ).fetchone()
    
    if not pred:
        conn.close()
        flash("Report not found.", "danger")
        return redirect(url_for('reports'))
        
    patient = conn.execute(
        "SELECT * FROM patients WHERE patient_id = ?", (pred['patient_id'],)
    ).fetchone()
    conn.close()
    
    # Generate downloadable PDF report
    filename = f"report_{pred['patient_id'].replace('-', '_')}_{prediction_id}.pdf"
    
    # Map sqlite rows to dictionaries
    patient_dict = dict(patient)
    pred_dict = dict(pred)
    
    # Re-evaluate metrics for PDF summary
    metrics_summary = {}
    for model_name, res in evaluation_results.items():
        metrics_summary[model_name] = {
            'accuracy': res['accuracy'],
            'precision': res['precision'],
            'recall': res['recall'],
            'f1': res['f1']
        }
        
    pdf_path = generate_patient_pdf_report(
        patient_dict, 
        pred_dict, 
        metrics_summary, 
        filename
    )
    
    return send_file(pdf_path, as_attachment=True)

if __name__ == '__main__':
    # Build or verify default dataset and models on startup
    load_or_train_default()
    app.run(host='127.0.0.1', port=5000)
