#!/usr/bin/env python3
"""
Simple runner for Respiratory Disease Detection System
"""

import os
import sys
import webbrowser
from threading import Timer

# Add simulation directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'simulation'))

def open_browser():
    """Open browser when server starts"""
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 RESPIRATORY DISEASE DETECTION SYSTEM")
    print("="*60)
    print("\n🩺 Diseases Detected:")
    print("   • Pneumonia • Asthma • COPD • Bronchitis")
    print("\n🌡️ Sensors:")
    print("   • Audio Pattern Analysis")
    print("   • Temperature • Humidity • Air Quality")
    print("\n📊 Patent Features:")
    print("   • Multi-modal sensor fusion")
    print("   • Real-time disease progression prediction")
    print("   • Emergency alert system")
    print("\n" + "="*60)
    print("🌐 Starting server...")
    print("📱 Open: http://localhost:5000")
    print("⏱️  Press Ctrl+C to stop")
    print("="*60 + "\n")
    
    # Import and run
    from simulation.app import app
    
    # Open browser after 1 second
    Timer(1, open_browser).start()
    
    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000)