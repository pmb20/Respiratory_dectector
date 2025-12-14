#!/usr/bin/env python3
"""
RUN SCRIPT FOR RESPIRATORY DISEASE DETECTION SYSTEM
"""

import os
import sys
import webbrowser
from threading import Timer

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def open_browser():
    """Open browser when server starts"""
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    # Import and run the Flask app
    from simulation.app import app
    
    print("\n" + "="*70)
    print("🚀 ADVANCED RESPIRATORY DISEASE DETECTION SYSTEM")
    print("="*70)
    print("\n📊 Patent-Pending Features:")
    print("   • Multi-modal sensor fusion")
    print("   • Real-time disease progression prediction")
    print("   • Cross-disease correlation analysis")
    print("   • Environmental impact assessment")
    print("\n🩺 Diseases Detected:")
    print("   • Pneumonia • Asthma • COPD • Bronchitis • Bronchiectasis")
    print("\n🌡️ Sensors Simulated:")
    print("   • Audio Pattern Analysis • Temperature • Humidity • Air Quality")
    print("\n" + "="*70)
    print("🌐 Starting server...")
    print("📱 Open: http://localhost:5000")
    print("⏱️  Press Ctrl+C to stop")
    print("="*70 + "\n")
    
    # Open browser after 2 seconds
    Timer(2, open_browser).start()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)