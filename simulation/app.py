"""
MAIN FLASK APPLICATION FOR RESPIRATORY DISEASE DETECTION
Simplified version that definitely works
"""

from flask import Flask, render_template, request, jsonify, Response
import numpy as np
import json
import time
import threading
from datetime import datetime
import os
import sys

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, 
           template_folder='templates',
           static_folder='static')
app.secret_key = 'respiratory_patent_2024'

# Create a simple audio processor class directly in app.py
class SimpleAudioProcessor:
    def __init__(self):
        self.disease_patterns = {
            'normal': {'rate': 16, 'confidence': 0.95},
            'asthma': {'rate': 24, 'confidence': 0.87},
            'pneumonia': {'rate': 28, 'confidence': 0.92},
            'copd': {'rate': 22, 'confidence': 0.81}
        }
    
    def extract_features(self, sample_type='normal'):
        """Extract simulated features"""
        pattern = self.disease_patterns.get(sample_type, self.disease_patterns['normal'])
        
        return {
            'disease': sample_type,
            'breathing_rate': pattern['rate'],
            'confidence': pattern['confidence'],
            'wheezing_present': sample_type in ['asthma', 'copd'],
            'crackles_present': sample_type == 'pneumonia'
        }

# Create a simple predictor class
class SimpleDiseasePredictor:
    def analyze(self, features, env_data):
        disease_map = {
            'normal': 'Normal Breathing',
            'asthma': 'Asthma Detected',
            'pneumonia': 'Pneumonia Detected', 
            'copd': 'COPD Detected'
        }
        
        disease = features.get('disease', 'normal')
        
        return {
            'primary_diagnosis': disease_map.get(disease, 'Analyzing...'),
            'confidence': features.get('confidence', 0.8),
            'severity': 'High' if disease in ['pneumonia', 'copd'] else 'Medium' if disease == 'asthma' else 'Low',
            'recommendations': self._get_recommendations(disease)
        }
    
    def _get_recommendations(self, disease):
        if disease == 'normal':
            return ['Normal breathing pattern', 'Continue monitoring']
        elif disease == 'asthma':
            return ['Use rescue inhaler', 'Avoid triggers', 'Monitor closely']
        elif disease == 'pneumonia':
            return ['Seek immediate medical care', 'Antibiotics may be needed', 'Rest and hydrate']
        elif disease == 'copd':
            return ['Use prescribed medications', 'Avoid smoke/pollution', 'Pulmonary rehab']
        return ['Consult healthcare provider']

# Initialize components
audio_processor = SimpleAudioProcessor()
predictor = SimpleDiseasePredictor()

# Sensor simulator
class EnvironmentalSensor:
    def __init__(self):
        self.temp = 25.0
        self.humidity = 45.0
        self.air_quality = 85
        
    def read_data(self):
        # Add small random variations
        self.temp += np.random.uniform(-0.1, 0.1)
        self.humidity += np.random.uniform(-1, 1)
        self.humidity = np.clip(self.humidity, 20, 80)
        self.air_quality += np.random.uniform(-2, 2)
        self.air_quality = np.clip(self.air_quality, 0, 100)
        
        return {
            'temperature': round(self.temp, 1),
            'humidity': round(self.humidity, 1),
            'air_quality': round(self.air_quality, 1),
            'timestamp': datetime.now().strftime("%H:%M:%S")
        }

sensor_sim = EnvironmentalSensor()

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_analysis', methods=['POST'])
def start_analysis():
    data = request.json
    sample_type = data.get('sample_type', 'normal')
    
    # Store the disease type for waveform generation
    app.config['current_disease'] = sample_type
    
    # Simulate processing time
    time.sleep(1)
    
    # Get features and predict
    features = audio_processor.extract_features(sample_type)
    env_data = sensor_sim.read_data()
    prediction = predictor.analyze(features, env_data)
    
    return jsonify({
        'status': 'success',
        'prediction': prediction,
        'environment': env_data,
        'waveform': generate_waveform(sample_type)
    })

@app.route('/analyze/<sample_type>')
def analyze(sample_type):
    """Quick analysis endpoint"""
    features = audio_processor.extract_features(sample_type)
    env_data = sensor_sim.read_data()
    prediction = predictor.analyze(features, env_data)
    
    app.config['current_disease'] = sample_type
    
    return jsonify({
        'success': True,
        'diagnosis': prediction,
        'sensor_data': env_data,
        'waveform': generate_waveform(sample_type)
    })

@app.route('/realtime_data')
def realtime_data():
    """Real-time data for monitoring"""
    env_data = sensor_sim.read_data()
    disease = app.config.get('current_disease', 'normal')
    
    return jsonify({
        'sensors': env_data,
        'waveform': generate_waveform(disease),
        'respiratory_rate': np.random.randint(12, 28),
        'heart_rate': np.random.randint(60, 100),
        'timestamp': datetime.now().strftime("%H:%M:%S.%f")[:-3]
    })

def generate_waveform(disease):
    """Generate disease-specific waveform"""
    t = np.linspace(0, 4*np.pi, 100)
    
    if disease == 'pneumonia':
        # Irregular with crackles
        wave = 0.7 * np.sin(1.5*t) * np.exp(-0.1*t)
        # Add some spikes
        spikes = np.zeros_like(t)
        spikes[20] = 0.5
        spikes[50] = 0.7
        spikes[80] = 0.4
        wave += spikes
    elif disease == 'asthma':
        # Wheezing pattern
        wave = 0.5 * np.sin(t) + 0.2 * np.sin(3*t)
    elif disease == 'copd':
        # Slow, irregular
        wave = 0.4 * np.sin(0.8*t) + 0.1 * np.sin(2*t)
    else:  # normal
        wave = 0.3 * np.sin(t)
    
    return wave.tolist()

@app.route('/emergency_check')
def emergency_check():
    """Check emergency status"""
    disease = app.config.get('current_disease', 'normal')
    
    if disease in ['pneumonia', 'copd']:
        return jsonify({
            'emergency': True,
            'message': '🚨 EMERGENCY: Severe respiratory condition detected!',
            'actions': ['Alert emergency contacts', 'Prepare for hospital']
        })
    elif disease == 'asthma':
        return jsonify({
            'emergency': False,
            'message': '⚠️ Warning: Asthma symptoms detected',
            'actions': ['Use inhaler', 'Monitor closely']
        })
    else:
        return jsonify({
            'emergency': False,
            'message': '✅ Normal breathing pattern',
            'actions': ['Continue monitoring']
        })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 RESPIRATORY DISEASE DETECTION SYSTEM")
    print("="*60)
    print("📡 Server starting on http://localhost:5000")
    print("🩺 Diseases: Normal, Asthma, Pneumonia, COPD")
    print("🌡️ Sensors: Temperature, Humidity, Air Quality")
    print("="*60)
    
    # Initialize config
    app.config['current_disease'] = 'normal'
    
    app.run(debug=True, host='0.0.0.0', port=5000)