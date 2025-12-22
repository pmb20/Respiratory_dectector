"""
Setup environment for ML training
"""

import os
import sys
import subprocess

def setup_environment():
    """Setup training environment"""
    print("🔧 Setting up ML training environment...")
    
    # Install required packages
    requirements = [
        'tensorflow==2.13.0',
        'librosa==0.10.0',
        'scikit-learn==1.3.0',
        'numpy==1.24.3',
        'pandas==2.0.3',
        'matplotlib==3.7.2',
        'seaborn==0.12.2',
        'plotly==5.17.0',
        'kaggle',
        'soundfile==0.12.1',
        'pydub==0.25.1',
        'imbalanced-learn==0.11.0'
    ]
    
    for package in requirements:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    print("✅ Environment setup complete!")

if __name__ == "__main__":
    setup_environment()