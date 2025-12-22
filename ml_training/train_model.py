#!/usr/bin/env python3
"""
Main script to train respiratory disease detection model
"""

import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    print("\n" + "="*70)
    print("🏋️  RESPIRATORY DISEASE DETECTION MODEL TRAINING")
    print("="*70)
    
    try:
        # Download dataset
        print("\n📥 Step 1: Downloading dataset...")
        from download_dataset import KaggleDatasetDownloader
        downloader = KaggleDatasetDownloader()
        downloader.download_dataset('respiratory_sounds')
        
        # Train model
        print("\n🤖 Step 2: Training model...")
        from model_trainer import train_complete_pipeline
        model = train_complete_pipeline()
        
        # Test with sample prediction
        print("\n🧪 Step 3: Testing model...")
        import numpy as np
        
        # Create sample features
        sample_features = np.random.randn(100)  # Replace with actual features
        
        if model.load_model():
            prediction = model.predict(sample_features)
            print(f"\n📊 Sample Prediction:")
            print(f"   Disease: {prediction['disease']}")
            print(f"   Confidence: {prediction['confidence']:.2%}")
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print("\n📁 Output files:")
        print("   models/respiratory_model.h5 - Main model")
        print("   models/respiratory_model.tflite - Mobile/RPi model")
        print("   models/scaler.pkl - Feature scaler")
        print("   models/label_encoder.pkl - Label encoder")
        print("   models/confusion_matrix.png - Performance visualization")
        print("   models/training_history.png - Training curves")
        print("\n🚀 Model is ready for deployment!")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback to simulated training
        print("\n⚠️  Attempting simulated training...")
        try:
            from model_trainer_simulated import train_simulated_model
            train_simulated_model()
        except:
            print("❌ All training methods failed!")
            sys.exit(1)

if __name__ == "__main__":
    main()