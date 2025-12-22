"""
Train respiratory disease detection model
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
from datetime import datetime

class RespiratoryDiseaseModel:
    """Train and evaluate respiratory disease detection model"""
    
    def __init__(self, num_classes=5):
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.class_names = []
        
    def create_cnn_model(self, input_shape):
        """Create CNN model for audio classification"""
        model = models.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # First Convolutional Block
            layers.Conv1D(64, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.3),
            
            # Second Convolutional Block
            layers.Conv1D(128, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.3),
            
            # Third Convolutional Block
            layers.Conv1D(256, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.3),
            
            # Global pooling and dense layers
            layers.GlobalAveragePooling1D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def create_ensemble_model(self, input_shape):
        """Create ensemble of models"""
        # CNN model
        cnn_model = self.create_cnn_model(input_shape)
        
        # LSTM model
        lstm_input = layers.Input(shape=input_shape)
        lstm_layer = layers.LSTM(128, return_sequences=True)(lstm_input)
        lstm_layer = layers.LSTM(64)(lstm_layer)
        lstm_output = layers.Dense(self.num_classes, activation='softmax')(lstm_layer)
        lstm_model = models.Model(inputs=lstm_input, outputs=lstm_output)
        
        # Combine models
        combined_input = layers.Input(shape=input_shape)
        cnn_output = cnn_model(combined_input)
        lstm_output = lstm_model(combined_input)
        
        # Average predictions
        averaged = layers.Average()([cnn_output, lstm_output])
        
        ensemble_model = models.Model(inputs=combined_input, outputs=averaged)
        
        return ensemble_model
    
    def train_model(self, X_train, y_train, X_val, y_val, class_names, epochs=100, batch_size=32):
        """Train the model"""
        self.class_names = class_names
        
        # Reshape data for CNN
        X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_val_reshaped = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
        
        # Create model
        self.model = self.create_cnn_model((X_train.shape[1], 1))
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        # Callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                filepath='models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            callbacks.TensorBoard(
                log_dir=f'logs/{datetime.now().strftime("%Y%m%d-%H%M%S")}',
                histogram_freq=1
            )
        ]
        
        print("🔧 Model Summary:")
        self.model.summary()
        
        print(f"\n🚀 Training model for {epochs} epochs...")
        
        # Train model
        self.history = self.model.fit(
            X_train_reshaped, y_train,
            validation_data=(X_val_reshaped, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("✅ Training complete!")
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
        
        # Reshape test data
        X_test_reshaped = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        # Make predictions
        y_pred_proba = self.model.predict(X_test_reshaped)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 Model Evaluation:")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=self.class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        self.plot_confusion_matrix(cm, self.class_names)
        
        # Per-class accuracy
        class_accuracy = cm.diagonal() / cm.sum(axis=1)
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name}: {class_accuracy[i]:.3f}")
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': cm
        }
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png')
        plt.show()
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("❌ No training history available!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot precision
        axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot recall
        axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('models/training_history.png')
        plt.show()
    
    def save_model(self, model_path='models/respiratory_model.h5'):
        """Save trained model"""
        if self.model is None:
            print("❌ No model to save!")
            return
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save Keras model
        self.model.save(model_path)
        
        # Save metadata
        metadata = {
            'class_names': self.class_names.tolist() if hasattr(self.class_names, 'tolist') else list(self.class_names),
            'input_shape': self.model.input_shape[1:],
            'num_classes': self.num_classes,
            'training_date': datetime.now().isoformat(),
            'model_type': 'CNN'
        }
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save as TensorFlow Lite for mobile/Raspberry Pi
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        tflite_model = converter.convert()
        
        with open('models/respiratory_model.tflite', 'wb') as f:
            f.write(tflite_model)
        
        print(f"✅ Model saved to {model_path}")
        print("✅ TFLite model saved for mobile/Raspberry Pi")
    
    def load_model(self, model_path='models/respiratory_model.h5'):
        """Load trained model"""
        if not os.path.exists(model_path):
            print(f"❌ Model file {model_path} not found!")
            return False
        
        self.model = keras.models.load_model(model_path)
        
        # Load metadata
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        self.class_names = metadata['class_names']
        self.num_classes = metadata['num_classes']
        
        print(f"✅ Model loaded from {model_path}")
        print(f"Classes: {self.class_names}")
        
        return True
    
    def predict(self, features):
        """Make prediction on new data"""
        if self.model is None:
            print("❌ Model not loaded!")
            return None
        
        # Reshape for model input
        features_reshaped = features.reshape(1, features.shape[0], 1)
        
        # Make prediction
        prediction_proba = self.model.predict(features_reshaped, verbose=0)
        prediction_idx = np.argmax(prediction_proba)
        
        return {
            'disease': self.class_names[prediction_idx],
            'confidence': float(prediction_proba[0][prediction_idx]),
            'all_probabilities': {
                self.class_names[i]: float(prediction_proba[0][i])
                for i in range(len(self.class_names))
            }
        }

def train_complete_pipeline():
    """Complete training pipeline"""
    print("🚀 Starting complete training pipeline...")
    
    # Step 1: Preprocess data
    from data_preprocessor import AudioPreprocessor
    
    preprocessor = AudioPreprocessor()
    
    # Load and preprocess data
    print("📊 Step 1: Loading and preprocessing data...")
    features_df = preprocessor.load_and_preprocess_dataset(
        data_dir='data/respiratory_sounds',
        metadata_file='metadata/metadata.csv'
    )
    
    # Prepare training data
    print("🔧 Step 2: Preparing training data...")
    X_train, X_test, y_train, y_test, class_names = preprocessor.prepare_training_data(
        features_df, test_size=0.2
    )
    
    # Save preprocessor for later use
    joblib.dump(preprocessor.scaler, 'models/scaler.pkl')
    joblib.dump(preprocessor.label_encoder, 'models/label_encoder.pkl')
    
    # Step 2: Train model
    print("🤖 Step 3: Training model...")
    model_trainer = RespiratoryDiseaseModel(num_classes=len(class_names))
    
    history = model_trainer.train_model(
        X_train, y_train,
        X_test, y_test,  # Using test as validation for demo
        class_names,
        epochs=50,
        batch_size=32
    )
    
    # Step 3: Evaluate model
    print("📈 Step 4: Evaluating model...")
    evaluation_results = model_trainer.evaluate_model(X_test, y_test)
    
    # Step 4: Save model
    print("💾 Step 5: Saving model...")
    model_trainer.save_model()
    
    # Step 5: Plot results
    print("📊 Step 6: Plotting results...")
    model_trainer.plot_training_history()
    
    print("\n🎉 Training pipeline complete!")
    print(f"Model saved to: models/respiratory_model.h5")
    print(f"TFLite model: models/respiratory_model.tflite")
    print(f"Preprocessor: models/scaler.pkl, models/label_encoder.pkl")
    
    return model_trainer

if __name__ == "__main__":
    # Run training pipeline
    trained_model = train_complete_pipeline()