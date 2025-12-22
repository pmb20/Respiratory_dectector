"""
Simulated training for when Kaggle dataset is not available
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import os

def create_simulated_data():
    """Create simulated training data"""
    n_samples = 1000
    n_features = 100
    
    # Simulate features for different diseases
    X = []
    y = []
    
    diseases = ['normal', 'asthma', 'pneumonia', 'copd', 'bronchitis']
    
    for disease_idx, disease in enumerate(diseases):
        for _ in range(n_samples // len(diseases)):
            if disease == 'normal':
                # Normal breathing: regular pattern
                features = np.random.normal(0, 0.5, n_features)
            elif disease == 'asthma':
                # Asthma: higher frequency components
                features = np.random.normal(0.3, 0.6, n_features)
                features[50:70] += np.random.normal(0.8, 0.2, 20)  # Wheezing range
            elif disease == 'pneumonia':
                # Pneumonia: irregular with spikes
                features = np.random.normal(0.5, 0.8, n_features)
                # Add crackle-like spikes
                spike_indices = np.random.choice(n_features, 10, replace=False)
                features[spike_indices] += np.random.normal(2, 0.5, 10)
            elif disease == 'copd':
                # COPD: lower frequency, more energy
                features = np.random.normal(0.4, 0.7, n_features)
                features[20:40] += np.random.normal(0.6, 0.3, 20)
            else:  # bronchitis
                # Bronchitis: moderate irregularities
                features = np.random.normal(0.2, 0.6, n_features)
                features[60:80] += np.random.normal(0.4, 0.2, 20)
            
            X.append(features)
            y.append(disease_idx)
    
    return np.array(X), np.array(y), diseases

def train_simulated_model():
    """Train model with simulated data"""
    print("🎭 Training with simulated data...")
    
    # Create simulated data
    X, y, class_names = create_simulated_data()
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Create and train simple model
    model = keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(X.shape[1],)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(class_names), activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Simulated model accuracy: {accuracy:.2%}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save('models/simulated_model.h5')
    
    # Save metadata
    metadata = {
        'class_names': class_names,
        'accuracy': float(accuracy),
        'note': 'Trained on simulated data'
    }
    
    with open('models/simulated_model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("✅ Simulated model saved to models/simulated_model.h5")
    
    return model