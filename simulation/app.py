# app.py
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, session
from flask_socketio import SocketIO, emit
import pickle
import json
import threading
import time
from datetime import datetime
import random
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'respiratory_system_2024'
socketio = SocketIO(app, cors_allowed_origins="*")

# Load pre-trained models (in real scenario, you'd train these)
class RespiratoryModels:
    def __init__(self):
        # Simulated trained models - in production, load actual trained models
        self.models = {
            'asthma': self.create_dummy_model(),
            'pneumonia': self.create_dummy_model(),
            'copd': self.create_dummy_model(),
            'normal': self.create_dummy_model()
        }
        
        # Feature names based on real respiratory data
        self.features = [
            'respiratory_rate', 'tidal_volume', 'fev1_fvc_ratio',
            'peak_flow', 'spo2', 'heart_rate',
            'temperature', 'humidity', 'air_quality_index',
            'cough_frequency', 'wheeze_detected', 'chest_tightness'
        ]
        
        # Patient database simulation
        self.patients = {
            'RESP2024-001': {
                'name': 'John Smith',
                'age': 45,
                'history': 'Mild asthma, non-smoker',
                'baseline': {
                    'respiratory_rate': 16,
                    'peak_flow': 450,
                    'spo2': 98
                }
            }
        }
    
    def create_dummy_model(self):
        """Create a dummy model for demonstration"""
        return {
            'scaler': StandardScaler(),
            'coefficients': np.random.randn(12),
            'intercept': random.uniform(-2, 2)
        }
    
    def extract_features(self, sensor_data):
        """Extract features from sensor data"""
        features = {
            'respiratory_rate': sensor_data.get('breathing_rate', 15),
            'tidal_volume': sensor_data.get('tidal_volume', 500),
            'fev1_fvc_ratio': sensor_data.get('fev1_fvc', 0.75),
            'peak_flow': sensor_data.get('peak_flow', 400),
            'spo2': sensor_data.get('spo2', 97),
            'heart_rate': sensor_data.get('heart_rate', 72),
            'temperature': sensor_data.get('temperature', 36.6),
            'humidity': sensor_data.get('humidity', 45),
            'air_quality_index': sensor_data.get('air_quality', 50),
            'cough_frequency': sensor_data.get('cough_freq', 0),
            'wheeze_detected': sensor_data.get('wheeze', 0),
            'chest_tightness': sensor_data.get('chest_tightness', 0)
        }
        return np.array([features[feat] for feat in self.features])
    
    def predict_disease(self, disease_type, sensor_data):
        """Make prediction for specific disease"""
        # Extract features
        X = self.extract_features(sensor_data)
        X = X.reshape(1, -1)
        
        # Get model
        model = self.models[disease_type]
        
        # Scale features (simulated)
        X_scaled = model['scaler'].fit_transform(X)
        
        # Make prediction (simulated logistic regression)
        linear_output = np.dot(X_scaled, model['coefficients']) + model['intercept']
        probability = 1 / (1 + np.exp(-linear_output))
        
        # Adjust probability based on disease type and sensor patterns
        if disease_type == 'asthma':
            if sensor_data.get('wheeze', 0) > 0.5:
                probability *= 1.3
            if sensor_data.get('peak_flow', 400) < 300:
                probability *= 1.2
                
        elif disease_type == 'pneumonia':
            if sensor_data.get('temperature', 36.6) > 38.0:
                probability *= 1.4
            if sensor_data.get('spo2', 97) < 94:
                probability *= 1.3
                
        elif disease_type == 'copd':
            if sensor_data.get('fev1_fvc', 0.75) < 0.7:
                probability *= 1.5
            if sensor_data.get('cough_freq', 0) > 5:
                probability *= 1.2
                
        elif disease_type == 'normal':
            # Normal conditions
            if (sensor_data.get('spo2', 97) > 95 and 
                sensor_data.get('respiratory_rate', 15) >= 12 and 
                sensor_data.get('respiratory_rate', 15) <= 20):
                probability *= 1.4
        
        # Clip probability
        probability = min(float(probability[0]), 0.99)
        
        return {
            'disease': disease_type,
            'probability': round(probability * 100, 2),
            'confidence': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def emergency_check(self, sensor_data):
        """Check for emergency conditions"""
        alerts = []
        
        # Critical thresholds
        if sensor_data.get('spo2', 97) < 90:
            alerts.append({
                'type': 'CRITICAL',
                'message': f'Low oxygen saturation: {sensor_data.get("spo2")}%',
                'action': 'Administer oxygen immediately'
            })
        
        if sensor_data.get('respiratory_rate', 15) > 30:
            alerts.append({
                'type': 'WARNING',
                'message': f'High respiratory rate: {sensor_data.get("respiratory_rate")} breaths/min',
                'action': 'Consider bronchodilator'
            })
        
        if sensor_data.get('peak_flow', 400) < 200:
            alerts.append({
                'type': 'WARNING',
                'message': f'Low peak flow: {sensor_data.get("peak_flow")} L/min',
                'action': 'Use rescue inhaler'
            })
        
        if sensor_data.get('temperature', 36.6) > 39.0:
            alerts.append({
                'type': 'WARNING',
                'message': f'High fever: {sensor_data.get("temperature")}°C',
                'action': 'Administer antipyretics'
            })
        
        return alerts

# Initialize models
models = RespiratoryModels()

# Real-time sensor simulation
class SensorSimulator:
    def __init__(self):
        self.running = False
        self.sensor_thread = None
        
    def generate_sensor_data(self, pattern='normal'):
        """Generate realistic sensor data based on respiratory pattern"""
        
        base_data = {
            'temperature': round(random.uniform(36.0, 37.5), 1),
            'humidity': random.randint(40, 60),
            'air_quality': random.randint(30, 70),
            'timestamp': datetime.now().strftime('%H:%M:%S')
        }
        
        if pattern == 'asthma':
            return {
                **base_data,
                'breathing_rate': random.randint(22, 35),
                'tidal_volume': random.randint(300, 500),
                'fev1_fvc': round(random.uniform(0.6, 0.75), 2),
                'peak_flow': random.randint(150, 300),
                'spo2': random.randint(92, 96),
                'heart_rate': random.randint(85, 110),
                'cough_freq': random.randint(3, 8),
                'wheeze': random.uniform(0.6, 0.9),
                'chest_tightness': random.uniform(0.7, 0.95)
            }
        elif pattern == 'pneumonia':
            return {
                **base_data,
                'breathing_rate': random.randint(25, 40),
                'tidal_volume': random.randint(250, 400),
                'fev1_fvc': round(random.uniform(0.65, 0.8), 2),
                'peak_flow': random.randint(200, 350),
                'spo2': random.randint(88, 94),
                'heart_rate': random.randint(95, 120),
                'cough_freq': random.randint(5, 10),
                'wheeze': random.uniform(0.3, 0.6),
                'chest_tightness': random.uniform(0.4, 0.7),
                'temperature': round(random.uniform(38.0, 39.5), 1)
            }
        elif pattern == 'copd':
            return {
                **base_data,
                'breathing_rate': random.randint(18, 28),
                'tidal_volume': random.randint(400, 550),
                'fev1_fvc': round(random.uniform(0.5, 0.7), 2),
                'peak_flow': random.randint(100, 250),
                'spo2': random.randint(90, 95),
                'heart_rate': random.randint(80, 100),
                'cough_freq': random.randint(4, 7),
                'wheeze': random.uniform(0.5, 0.8),
                'chest_tightness': random.uniform(0.6, 0.9)
            }
        else:  # normal
            return {
                **base_data,
                'breathing_rate': random.randint(12, 20),
                'tidal_volume': random.randint(450, 600),
                'fev1_fvc': round(random.uniform(0.75, 0.85), 2),
                'peak_flow': random.randint(350, 500),
                'spo2': random.randint(96, 100),
                'heart_rate': random.randint(60, 80),
                'cough_freq': random.randint(0, 2),
                'wheeze': random.uniform(0.0, 0.2),
                'chest_tightness': random.uniform(0.0, 0.3)
            }
    
    def start_simulation(self, pattern='normal'):
        """Start real-time sensor simulation"""
        self.running = True
        
        def simulate():
            while self.running:
                data = self.generate_sensor_data(pattern)
                
                # Emit to all connected clients
                socketio.emit('sensor_update', {
                    'sensor_data': data,
                    'waveform': self.generate_waveform(pattern),
                    'patient_status': self.get_patient_status(data)
                })
                
                # Check for emergencies
                alerts = models.emergency_check(data)
                if alerts:
                    socketio.emit('emergency_alert', {
                        'alerts': alerts,
                        'timestamp': datetime.now().strftime('%H:%M:%S')
                    })
                
                time.sleep(2)  # Update every 2 seconds
        
        self.sensor_thread = threading.Thread(target=simulate)
        self.sensor_thread.daemon = True
        self.sensor_thread.start()
    
    def stop_simulation(self):
        """Stop sensor simulation"""
        self.running = False
    
    def generate_waveform(self, pattern):
        """Generate breathing pattern waveform"""
        t = np.linspace(0, 4*np.pi, 100)
        
        if pattern == 'asthma':
            # Irregular, wheezy pattern
            waveform = 0.5 * np.sin(2*t) + 0.3 * np.sin(5*t) + 0.2 * np.random.randn(100)
        elif pattern == 'pneumonia':
            # Shallow, rapid pattern
            waveform = 0.3 * np.sin(3*t) + 0.1 * np.random.randn(100)
        elif pattern == 'copd':
            # Prolonged expiration
            waveform = 0.4 * np.sin(1.5*t) * (1 + 0.3 * np.sin(0.5*t))
        else:  # normal
            # Regular sinusoidal pattern
            waveform = 0.5 * np.sin(t)
        
        # Normalize and format
        waveform = (waveform - waveform.min()) / (waveform.max() - waveform.min())
        return waveform.tolist()
    
    def get_patient_status(self, data):
        """Calculate patient status metrics"""
        spo2 = data.get('spo2', 97)
        rr = data.get('breathing_rate', 15)
        
        if spo2 < 90 or rr > 30:
            status = "Critical"
            color = "red"
        elif spo2 < 94 or rr > 25:
            status = "Warning"
            color = "orange"
        else:
            status = "Stable"
            color = "green"
        
        return {
            'status': status,
            'color': color,
            'spo2': spo2,
            'respiratory_rate': rr,
            'peak_flow': data.get('peak_flow', 400)
        }

# Initialize sensor simulator
sensor_sim = SensorSimulator()

# Routes
@app.route('/')
def index():
    """Main dashboard"""
    return render_template('index.html', 
                         patient_id='RESP2024-001',
                         patient_name='John Smith',
                         diseases=['Normal', 'Asthma', 'Pneumonia', 'COPD'])

@app.route('/analyze/<disease>', methods=['POST'])
def analyze_disease(disease):
    """Analyze for specific disease"""
    try:
        # Get sensor data from request or use current simulation
        sensor_data = request.json.get('sensor_data', {})
        
        if not sensor_data:
            # Generate sample data if none provided
            sensor_data = sensor_sim.generate_sensor_data(disease.lower())
        
        # Make prediction
        result = models.predict_disease(disease.lower(), sensor_data)
        
        # Get patient info
        patient_info = models.patients.get('Sudiksha', {})
        
        return jsonify({
            'success': True,
            'result': result,
            'patient': patient_info,
            'sensor_data': sensor_data,
            'recommendations': get_recommendations(disease.lower(), result['probability'])
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/emergency_check', methods=['POST'])
def check_emergency():
    """Perform emergency check"""
    try:
        sensor_data = request.json.get('sensor_data', {})
        
        if not sensor_data:
            sensor_data = sensor_sim.generate_sensor_data('asthma')
        
        alerts = models.emergency_check(sensor_data)
        
        return jsonify({
            'success': True,
            'alerts': alerts,
            'critical': any(alert['type'] == 'CRITICAL' for alert in alerts),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/start_monitoring', methods=['POST'])
def start_monitoring():
    """Start real-time monitoring"""
    try:
        pattern = request.json.get('pattern', 'normal')
        sensor_sim.start_simulation(pattern)
        
        return jsonify({
            'success': True,
            'message': f'Monitoring started with {pattern} pattern',
            'monitoring': True
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/stop_monitoring', methods=['POST'])
def stop_monitoring():
    """Stop real-time monitoring"""
    try:
        sensor_sim.stop_simulation()
        
        return jsonify({
            'success': True,
            'message': 'Monitoring stopped',
            'monitoring': False
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/patient/<patient_id>')
def get_patient(patient_id):
    """Get patient information"""
    patient = models.patients.get(patient_id)
    
    if patient:
        return jsonify({
            'success': True,
            'patient': patient,
            'last_check': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    else:
        return jsonify({'success': False, 'error': 'Patient not found'})

def get_recommendations(disease, probability):
    """Get recommendations based on disease and probability"""
    recommendations = []
    
    if disease == 'asthma':
        if probability > 70:
            recommendations = [
                'Use rescue inhaler (albuterol)',
                'Monitor peak flow every 2 hours',
                'Consider corticosteroid inhaler',
                'Avoid triggers (dust, pollen)'
            ]
        elif probability > 40:
            recommendations = [
                'Use maintenance inhaler',
                'Monitor symptoms',
                'Keep rescue inhaler available',
                'Schedule follow-up with pulmonologist'
            ]
    
    elif disease == 'pneumonia':
        if probability > 70:
            recommendations = [
                'Start antibiotic therapy',
                'Administer oxygen if SpO2 < 92%',
                'Monitor temperature and respiratory rate',
                'Chest X-ray recommended'
            ]
    
    elif disease == 'copd':
        if probability > 70:
            recommendations = [
                'Use long-acting bronchodilator',
                'Pulmonary rehabilitation',
                'Oxygen therapy if indicated',
                'Smoking cessation counseling'
            ]
    
    elif disease == 'normal':
        if probability > 70:
            recommendations = [
                'Continue current management',
                'Regular exercise',
                'Annual pulmonary function test',
                'Maintain healthy lifestyle'
            ]
    
    # Add general recommendations
    recommendations.append('Maintain hydration')
    recommendations.append('Rest as needed')
    
    return recommendations

# WebSocket events
@socketio.on('connect')
def handle_connect():
    print(f'Client connected: {request.sid}')
    emit('connection_response', {'status': 'connected', 'message': 'Welcome to Respiratory Monitoring System'})

@socketio.on('disconnect')
def handle_disconnect():
    print(f'Client disconnected: {request.sid}')

# Run the application
if __name__ == '__main__':
    print('=' * 60)
    print('🚀 RESPIRATORY DISEASE DETECTION SYSTEM')
    print('=' * 60)
    print('📡 Server starting on http://localhost:5000')
    print('🩺 Diseases: Normal, Asthma, Pneumonia, COPD')
    print('🌡️ Sensors: Temperature, Humidity, Air Quality, SpO2, Respiratory Rate')
    print('=' * 60)
    
    socketio.run(app, 
                 host='0.0.0.0', 
                 port=5000, 
                 debug=True, 
                 allow_unsafe_werkzeug=True)