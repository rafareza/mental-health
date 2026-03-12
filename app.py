"""
Flask Application for Mental Health Detection
Uses pre-trained SVM and Naive Bayes models for:
  1. Depression Detection
  2. Stress Type Detection
  3. Stress Level Detection
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# ============================================================
# Load Models
# ============================================================
MODELS_DIR = 'models'

def load_model(name):
    return joblib.load(os.path.join(MODELS_DIR, name))

# Depression
dep_svm = load_model('depression_svm.pkl')
dep_nb = load_model('depression_nb.pkl')
dep_scaler = load_model('depression_scaler.pkl')
dep_encoders = load_model('depression_encoders.pkl')
dep_features = load_model('depression_features.pkl')

# Stress Type
stress_svm = load_model('stress_svm.pkl')
stress_nb = load_model('stress_nb.pkl')
stress_scaler = load_model('stress_scaler.pkl')
stress_label_encoder = load_model('stress_label_encoder.pkl')
stress_features = load_model('stress_features.pkl')

# Stress Level
level_svm = load_model('stress_level_svm.pkl')
level_nb = load_model('stress_level_nb.pkl')
level_scaler = load_model('stress_level_scaler.pkl')
level_features = load_model('stress_level_features.pkl')
level_map = load_model('stress_level_map.pkl')


# ============================================================
# Web Routes
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/depression')
def depression_page():
    return render_template('depression.html')

@app.route('/stress')
def stress_page():
    return render_template('stress.html')

@app.route('/stress-level')
def stress_level_page():
    return render_template('stress_level.html')


# ============================================================
# API: Depression Prediction
# ============================================================
@app.route('/api/predict/depression', methods=['POST'])
def predict_depression():
    try:
        data = request.form
        algorithm = data.get('algorithm', 'svm')

        # Map form values
        gender = data.get('gender')
        age = float(data.get('age'))
        academic_pressure = float(data.get('academic_pressure'))
        study_satisfaction = float(data.get('study_satisfaction'))
        sleep_duration = data.get('sleep_duration')
        dietary_habits = data.get('dietary_habits')
        suicidal_thoughts = data.get('suicidal_thoughts')
        study_hours = float(data.get('study_hours'))
        financial_stress = float(data.get('financial_stress'))
        family_history = data.get('family_history')

        # Encode categorical features using saved encoders
        gender_enc = dep_encoders['Gender'].transform([gender])[0]
        sleep_enc = dep_encoders['Sleep Duration'].transform([sleep_duration])[0]
        dietary_enc = dep_encoders['Dietary Habits'].transform([dietary_habits])[0]
        suicidal_enc = dep_encoders['Have you ever had suicidal thoughts ?'].transform([suicidal_thoughts])[0]
        family_enc = dep_encoders['Family History of Mental Illness'].transform([family_history])[0]

        features = np.array([[gender_enc, age, academic_pressure, study_satisfaction,
                              sleep_enc, dietary_enc, suicidal_enc, study_hours,
                              financial_stress, family_enc]])

        features_scaled = dep_scaler.transform(features)

        if algorithm == 'svm':
            model = dep_svm
            algo_name = 'Support Vector Machine (SVM)'
        else:
            model = dep_nb
            algo_name = 'Naive Bayes'

        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]

        result_label = dep_encoders['Depression'].inverse_transform([prediction])[0]
        confidence = float(max(probabilities)) * 100

        return render_template('result.html',
                               test_type='Deteksi Depresi',
                               algorithm=algo_name,
                               result=result_label,
                               result_class='danger' if result_label == 'Yes' else 'success',
                               result_desc='Terindikasi Depresi' if result_label == 'Yes' else 'Tidak Terindikasi Depresi',
                               confidence=f"{confidence:.1f}%",
                               probabilities=probabilities.tolist(),
                               labels=['Tidak Depresi', 'Depresi'])
    except Exception as e:
        return render_template('result.html',
                               test_type='Deteksi Depresi',
                               error=str(e))


# ============================================================
# API: Stress Type Prediction
# ============================================================
@app.route('/api/predict/stress', methods=['POST'])
def predict_stress():
    try:
        data = request.form
        algorithm = data.get('algorithm', 'svm')

        feature_values = []
        for feat in stress_features:
            val = float(data.get(feat, 0))
            feature_values.append(val)

        features = np.array([feature_values])
        features_scaled = stress_scaler.transform(features)

        if algorithm == 'svm':
            model = stress_svm
            algo_name = 'Support Vector Machine (SVM)'
        else:
            model = stress_nb
            algo_name = 'Naive Bayes'

        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]

        result_label = stress_label_encoder.inverse_transform([prediction])[0]
        confidence = float(max(probabilities)) * 100

        # Shorten label for display
        if 'Distress' in result_label:
            short_label = 'Distress (Stres Negatif)'
            result_class = 'danger'
        elif 'Eustress' in result_label:
            short_label = 'Eustress (Stres Positif)'
            result_class = 'warning'
        else:
            short_label = 'Tidak Ada Stres'
            result_class = 'success'

        return render_template('result.html',
                               test_type='Deteksi Tipe Stres',
                               algorithm=algo_name,
                               result=short_label,
                               result_class=result_class,
                               result_desc=result_label,
                               confidence=f"{confidence:.1f}%",
                               probabilities=probabilities.tolist(),
                               labels=stress_label_encoder.classes_.tolist())
    except Exception as e:
        return render_template('result.html',
                               test_type='Deteksi Tipe Stres',
                               error=str(e))


# ============================================================
# API: Stress Level Prediction
# ============================================================
@app.route('/api/predict/stress-level', methods=['POST'])
def predict_stress_level():
    try:
        data = request.form
        algorithm = data.get('algorithm', 'svm')

        feature_values = []
        for feat in level_features:
            val = float(data.get(feat, 0))
            feature_values.append(val)

        features = np.array([feature_values])
        features_scaled = level_scaler.transform(features)

        if algorithm == 'svm':
            model = level_svm
            algo_name = 'Support Vector Machine (SVM)'
        else:
            model = level_nb
            algo_name = 'Naive Bayes'

        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]

        result_label = level_map.get(prediction, f'Level {prediction}')
        confidence = float(max(probabilities)) * 100

        if prediction == 2:
            result_class = 'danger'
        elif prediction == 1:
            result_class = 'warning'
        else:
            result_class = 'success'

        return render_template('result.html',
                               test_type='Deteksi Level Stres',
                               algorithm=algo_name,
                               result=result_label,
                               result_class=result_class,
                               result_desc=f'Level stres Anda terdeteksi: {result_label}',
                               confidence=f"{confidence:.1f}%",
                               probabilities=probabilities.tolist(),
                               labels=['Rendah', 'Sedang', 'Tinggi'])
    except Exception as e:
        return render_template('result.html',
                               test_type='Deteksi Level Stres',
                               error=str(e))


# ============================================================
# JSON API Endpoints (for external use)
# ============================================================
@app.route('/api/v1/predict/depression', methods=['POST'])
def api_depression():
    try:
        data = request.json
        algorithm = data.get('algorithm', 'svm')

        gender_enc = dep_encoders['Gender'].transform([data['gender']])[0]
        sleep_enc = dep_encoders['Sleep Duration'].transform([data['sleep_duration']])[0]
        dietary_enc = dep_encoders['Dietary Habits'].transform([data['dietary_habits']])[0]
        suicidal_enc = dep_encoders['Have you ever had suicidal thoughts ?'].transform([data['suicidal_thoughts']])[0]
        family_enc = dep_encoders['Family History of Mental Illness'].transform([data['family_history']])[0]

        features = np.array([[gender_enc, float(data['age']), float(data['academic_pressure']),
                              float(data['study_satisfaction']), sleep_enc, dietary_enc,
                              suicidal_enc, float(data['study_hours']),
                              float(data['financial_stress']), family_enc]])

        features_scaled = dep_scaler.transform(features)
        model = dep_svm if algorithm == 'svm' else dep_nb
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        result_label = dep_encoders['Depression'].inverse_transform([prediction])[0]

        return jsonify({
            'prediction': result_label,
            'confidence': float(max(probabilities)),
            'probabilities': probabilities.tolist(),
            'algorithm': algorithm
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/v1/predict/stress', methods=['POST'])
def api_stress():
    try:
        data = request.json
        algorithm = data.get('algorithm', 'svm')
        feature_values = [float(data.get(f, 0)) for f in stress_features]
        features_scaled = stress_scaler.transform(np.array([feature_values]))
        model = stress_svm if algorithm == 'svm' else stress_nb
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        result_label = stress_label_encoder.inverse_transform([prediction])[0]

        return jsonify({
            'prediction': result_label,
            'confidence': float(max(probabilities)),
            'probabilities': probabilities.tolist(),
            'algorithm': algorithm
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/v1/predict/stress-level', methods=['POST'])
def api_stress_level():
    try:
        data = request.json
        algorithm = data.get('algorithm', 'svm')
        feature_values = [float(data.get(f, 0)) for f in level_features]
        features_scaled = level_scaler.transform(np.array([feature_values]))
        model = level_svm if algorithm == 'svm' else level_nb
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        result_label = level_map.get(prediction, f'Level {prediction}')

        return jsonify({
            'prediction': result_label,
            'confidence': float(max(probabilities)),
            'probabilities': probabilities.tolist(),
            'algorithm': algorithm
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
