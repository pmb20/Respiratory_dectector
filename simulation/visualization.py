"""
Advanced 3D Visualization for Respiratory Patterns
Creates medical-grade visualizations for disease patterns
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
import json
import base64
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

class RealTimeVisualizer:
    """Creates advanced visualizations for respiratory analysis"""
    
    def __init__(self):
        self.colors = {
            'Normal': '#2E86AB',
            'Pneumonia': '#E63946',
            'Asthma': '#F4A261',
            'COPD': '#E76F51',
            'Bronchitis': '#2A9D8F',
            'Emergency': '#FF006E'
        }
        
    def generate_3d_visualization(self, results, audio_features):
        """Generate 3D visualization of respiratory patterns"""
        
        # Create multiple visualization components
        visualizations = {
            '3d_breathing_pattern': self._create_3d_breathing_pattern(audio_features),
            'disease_radar': self._create_disease_radar(results),
            'frequency_heatmap': self._create_frequency_heatmap(audio_features),
            'timeline_evolution': self._create_timeline_visualization(results),
            'comparative_analysis': self._create_comparative_visualization(results)
        }
        
        return visualizations
    
    def _create_3d_breathing_pattern(self, audio_features):
        """Create 3D visualization of breathing pattern"""
        # Generate 3D breathing pattern
        t = np.linspace(0, 4*np.pi, 100)
        
        # Simulate different disease patterns
        disease = audio_features.get('predicted_disease', 'Normal')
        
        if disease == 'Pneumonia':
            x = np.sin(t) * (1 + 0.3 * np.sin(3*t))
            y = np.cos(t) * (1 + 0.2 * np.sin(4*t))
            z = 0.5 * np.sin(2*t) * np.exp(-0.1*t)
        elif disease == 'Asthma':
            x = 0.8 * np.sin(t) + 0.2 * np.sin(5*t)
            y = 0.8 * np.cos(t) + 0.2 * np.cos(5*t)
            z = 0.3 * np.sin(3*t)
        elif disease == 'COPD':
            x = 0.6 * np.sin(0.8*t)
            y = 0.6 * np.cos(0.8*t)
            z = 0.4 * np.sin(t) * (t < 2*np.pi)
        else:  # Normal
            x = np.sin(t)
            y = np.cos(t)
            z = 0.1 * np.sin(2*t)
        
        # Create Plotly 3D figure
        fig = go.Figure(data=[
            go.Scatter3d(
                x=x, y=y, z=z,
                mode='lines+markers',
                line=dict(
                    color=self.colors.get(disease, '#2E86AB'),
                    width=4
                ),
                marker=dict(
                    size=4,
                    color=z,
                    colorscale='Viridis',
                    showscale=True
                ),
                name=f'{disease} Pattern'
            )
        ])
        
        fig.update_layout(
            title=f'3D Breathing Pattern: {disease}',
            scene=dict(
                xaxis_title='Inhale Phase',
                yaxis_title='Exhale Phase',
                zaxis_title='Sound Intensity',
                bgcolor='rgba(0,0,0,0)'
            ),
            showlegend=True,
            height=500
        )
        
        return fig.to_json()
    
    def _create_disease_radar(self, results):
        """Create radar chart for disease probabilities"""
        
        diseases = list(results.get('alternative_diagnoses', []))
        diseases.append({
            'disease': results['primary_diagnosis'],
            'confidence': results['confidence']
        })
        
        # Extract data for radar chart
        categories = []
        values = []
        
        for d in diseases[:5]:  # Top 5 diseases
            categories.append(d['disease'])
            values.append(d['confidence'] * 100)
        
        # Create radar chart
        fig = go.Figure(data=go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            line=dict(color='rgb(106,81,163)'),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=False,
            title='Disease Probability Radar',
            height=400
        )
        
        return fig.to_json()
    
    def _create_frequency_heatmap(self, audio_features):
        """Create frequency spectrum heatmap"""
        
        # Simulate frequency data
        time_points = np.linspace(0, 10, 50)
        frequencies = np.linspace(0, 5000, 50)
        
        # Create meshgrid
        T, F = np.meshgrid(time_points, frequencies)
        
        # Generate disease-specific pattern
        disease = audio_features.get('predicted_disease', 'Normal')
        
        if disease == 'Pneumonia':
            # Crackles show as vertical lines
            Z = np.exp(-(F - 500)**2 / (2*300**2))
            # Add some vertical streaks for crackles
            for i in range(5):
                t_pos = np.random.uniform(2, 8)
                Z += 0.5 * np.exp(-(T - t_pos)**2 / (2*0.2**2)) * np.exp(-(F - 300)**2 / (2*100**2))
                
        elif disease == 'Asthma':
            # Wheezing shows as horizontal bands
            Z = np.exp(-(F - 800)**2 / (2*200**2)) * (0.5 + 0.5 * np.sin(2*np.pi*T/3))
            
        elif disease == 'COPD':
            # Broad spectrum with variations
            Z = np.exp(-(F - 300)**2 / (2*400**2)) * (0.7 + 0.3 * np.sin(2*np.pi*T/5))
            
        else:  # Normal
            Z = np.exp(-(F - 250)**2 / (2*200**2)) * (0.9 + 0.1 * np.random.randn(50, 50))
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=Z,
            x=time_points,
            y=frequencies,
            colorscale='Viridis',
            colorbar=dict(title='Intensity')
        ))
        
        fig.update_layout(
            title=f'Frequency Spectrum Heatmap: {disease}',
            xaxis_title='Time (seconds)',
            yaxis_title='Frequency (Hz)',
            height=400
        )
        
        return fig.to_json()
    
    def _create_timeline_visualization(self, results):
        """Create timeline visualization of disease progression"""
        
        # Simulate timeline data
        hours = np.arange(0, 24, 0.5)
        
        # Generate disease progression
        disease = results['primary_diagnosis']
        severity = results['severity_score']
        
        if disease == 'Pneumonia':
            # Pneumonia typically worsens then improves with treatment
            progression = 0.7 * np.exp(-(hours - 12)**2 / (2*6**2)) + 0.3
            treatment_effect = np.maximum(0, 1 - np.exp(-hours/8))
            progression = progression * (1 - 0.6 * treatment_effect)
            
        elif disease == 'Asthma':
            # Asthma has variable pattern
            progression = 0.5 + 0.3 * np.sin(2*np.pi*hours/6) + 0.2 * np.random.randn(len(hours))
            progression = np.clip(progression, 0, 1)
            
        elif disease == 'COPD':
            # COPD is chronic with slow variations
            progression = 0.6 + 0.2 * np.sin(2*np.pi*hours/12) + 0.1 * np.random.randn(len(hours))
            
        else:  # Normal
            progression = 0.2 + 0.1 * np.random.randn(len(hours))
            progression = np.clip(progression, 0, 0.5)
        
        # Create timeline plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=hours,
            y=progression,
            mode='lines',
            name='Severity',
            line=dict(color=self.colors.get(disease, '#2E86AB'), width=3),
            fill='tozeroy',
            fillcolor=f'rgba{self._hex_to_rgb(self.colors.get(disease, "#2E86AB")) + (0.2,)}'
        ))
        
        # Add treatment markers if applicable
        if disease in ['Pneumonia', 'Asthma']:
            fig.add_vline(x=2, line_dash="dash", line_color="green", 
                         annotation_text="Treatment Start")
            fig.add_vline(x=8, line_dash="dash", line_color="orange", 
                         annotation_text="Follow-up")
        
        fig.update_layout(
            title=f'24-Hour Disease Progression: {disease}',
            xaxis_title='Hours',
            yaxis_title='Severity (0-1)',
            yaxis_range=[0, 1],
            height=400,
            showlegend=True
        )
        
        return fig.to_json()
    
    def _create_comparative_visualization(self, results):
        """Create comparative visualization with normal vs disease"""
        
        diseases = ['Normal', results['primary_diagnosis']]
        
        # Parameters to compare
        parameters = ['Breathing Rate', 'Sound Intensity', 'Frequency Range', 'Regularity', 'Cough Frequency']
        
        # Generate comparative data
        data = []
        for disease in diseases:
            if disease == 'Normal':
                values = [20, 0.5, 250, 0.9, 0.1]
            elif disease == 'Pneumonia':
                values = [28, 0.8, 500, 0.6, 0.8]
            elif disease == 'Asthma':
                values = [24, 0.7, 800, 0.7, 0.4]
            elif disease == 'COPD':
                values = [22, 0.6, 300, 0.8, 0.6]
            else:  # Bronchitis
                values = [20, 0.7, 200, 0.8, 0.9]
            
            data.append(go.Bar(
                name=disease,
                x=parameters,
                y=values,
                marker_color=self.colors.get(disease, '#2E86AB')
            ))
        
        fig = go.Figure(data=data)
        
        fig.update_layout(
            title=f'Comparative Analysis: Normal vs {results["primary_diagnosis"]}',
            barmode='group',
            height=400,
            yaxis_title='Value',
            showlegend=True
        )
        
        return fig.to_json()
    
    def simulate_disease_patterns(self, disease, disease_data):
        """Simulate specific disease patterns for demonstration"""
        
        visualizations = {
            'waveform': self._simulate_waveform(disease, disease_data),
            'spectrogram': self._simulate_spectrogram(disease, disease_data),
            'breathing_cycle': self._simulate_breathing_cycle(disease, disease_data)
        }
        
        return visualizations
    
    def _simulate_waveform(self, disease, disease_data):
        """Simulate disease-specific waveform"""
        
        t = np.linspace(0, 5, 1000)
        
        if disease.lower() == 'pneumonia':
            # Crackles pattern
            waveform = 0.5 * np.sin(2*np.pi*0.25*t)  # Base breathing
            # Add crackles
            for _ in range(15):
                pos = np.random.uniform(1, 4)
                idx = int(pos * 200)
                width = 20  # Short crackle
                if idx + width < len(t):
                    waveform[idx:idx+width] += 0.8 * np.random.randn(width)
                    
        elif disease.lower() == 'asthma':
            # Wheezing pattern
            waveform = 0.4 * np.sin(2*np.pi*0.3*t)  # Faster breathing
            # Add wheezing (high frequency during exhalation)
            wheeze = 0.3 * np.sin(2*np.pi*5*t)
            # Wheeze during second half of each breath cycle
            mask = (t % 2) > 1  # Exhalation phase
            waveform += wheeze * mask
            
        elif disease.lower() == 'copd':
            # COPD pattern - prolonged exhalation
            waveform = np.zeros_like(t)
            for i in range(3):  # 3 breath cycles
                start = i * 2
                # Inhale: 0.5s
                inhale_mask = (t >= start) & (t < start + 0.5)
                waveform[inhale_mask] = 0.6 * np.sin(2*np.pi*2*(t[inhale_mask] - start))
                # Exhale: 1.5s
                exhale_mask = (t >= start + 0.5) & (t < start + 2)
                waveform[exhale_mask] = 0.4 * np.sin(2*np.pi*0.67*(t[exhale_mask] - start - 0.5))
        
        else:  # Normal
            waveform = 0.3 * np.sin(2*np.pi*0.2*t) + 0.1 * np.random.randn(len(t))
        
        return waveform.tolist()
    
    def _simulate_spectrogram(self, disease, disease_data):
        """Simulate disease-specific spectrogram"""
        
        # Create time-frequency representation
        time_points = np.linspace(0, 5, 50)
        frequencies = np.linspace(0, 2000, 50)
        T, F = np.meshgrid(time_points, frequencies)
        
        if disease.lower() == 'pneumonia':
            # Crackles appear as vertical streaks
            Z = np.exp(-(F - 400)**2 / (2*300**2))
            # Add crackle streaks
            for _ in range(8):
                t_pos = np.random.uniform(1, 4)
                Z += 0.7 * np.exp(-(T - t_pos)**2 / (2*0.1**2)) * np.exp(-(F - 300)**2 / (2*150**2))
                
        elif disease.lower() == 'asthma':
            # Wheezing appears as horizontal band around 400-800Hz
            Z = np.exp(-(F - 600)**2 / (2*200**2)) * (0.6 + 0.4 * np.sin(2*np.pi*T/2))
            
        elif disease.lower() == 'copd':
            # Broad low-frequency pattern
            Z = np.exp(-(F - 200)**2 / (2*400**2)) * (0.8 + 0.2 * np.sin(2*np.pi*T/3))
            
        else:  # Normal
            Z = np.exp(-(F - 250)**2 / (2*200**2)) * (0.9 + 0.1 * np.random.randn(50, 50))
        
        return Z.tolist()
    
    def _simulate_breathing_cycle(self, disease, disease_data):
        """Simulate disease-specific breathing cycle"""
        
        angles = np.linspace(0, 2*np.pi, 100)
        
        if disease.lower() == 'pneumonia':
            # Irregular, shallow breaths
            radius = 0.5 + 0.3 * np.sin(4*angles) * np.exp(-angles)
            
        elif disease.lower() == 'asthma':
            # Fast, wheezy breaths
            radius = 0.7 + 0.2 * np.sin(8*angles) * (angles < np.pi)
            
        elif disease.lower() == 'copd':
            # Slow, prolonged exhalation
            radius = 0.6 + 0.1 * np.sin(2*angles) * (angles > np.pi/2)
            
        else:  # Normal
            radius = 0.8 + 0.1 * np.sin(2*angles)
        
        x = radius * np.cos(angles)
        y = radius * np.sin(angles)
        
        return {'x': x.tolist(), 'y': y.tolist()}
    
    def generate_demo_visualization(self):
        """Generate demo visualization for initial display"""
        
        return {
            '3d_pattern': self._create_demo_3d_pattern(),
            'live_monitor': self._create_demo_live_monitor(),
            'disease_comparison': self._create_demo_comparison()
        }
    
    def _create_demo_3d_pattern(self):
        """Create demo 3D pattern"""
        
        t = np.linspace(0, 4*np.pi, 100)
        x = np.sin(t) * (1 + 0.2 * np.sin(3*t))
        y = np.cos(t) * (1 + 0.15 * np.sin(4*t))
        z = 0.3 * np.sin(2*t)
        
        fig = go.Figure(data=[
            go.Scatter3d(
                x=x, y=y, z=z,
                mode='lines+markers',
                line=dict(color='#E63946', width=4),
                marker=dict(size=4, color=z, colorscale='Viridis')
            )
        ])
        
        fig.update_layout(
            title='3D Respiratory Pattern Analysis',
            scene=dict(
                xaxis_title='Inhale Phase',
                yaxis_title='Exhale Phase',
                zaxis_title='Sound Intensity'
            ),
            height=400
        )
        
        return fig.to_json()
    
    def _create_demo_live_monitor(self):
        """Create demo live monitor visualization"""
        
        time_points = np.arange(0, 60, 0.5)
        
        # Simulate multiple vital signs
        respiratory_rate = 20 + 5 * np.sin(2*np.pi*time_points/30) + 2 * np.random.randn(len(time_points))
        oxygen_saturation = 98 - 3 * np.sin(2*np.pi*time_points/45) + 1 * np.random.randn(len(time_points))
        heart_rate = 75 + 10 * np.sin(2*np.pi*time_points/20) + 3 * np.random.randn(len(time_points))
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=time_points, y=respiratory_rate,
            mode='lines',
            name='Respiratory Rate',
            line=dict(color='#2E86AB', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=time_points, y=oxygen_saturation,
            mode='lines',
            name='O₂ Saturation',
            line=dict(color='#2A9D8F', width=2),
            yaxis='y2'
        ))
        
        fig.add_trace(go.Scatter(
            x=time_points, y=heart_rate,
            mode='lines',
            name='Heart Rate',
            line=dict(color='#E63946', width=2),
            yaxis='y3'
        ))
        
        fig.update_layout(
            title='Real-time Vital Signs Monitoring',
            xaxis_title='Time (seconds)',
            yaxis=dict(title='Respiratory Rate (bpm)', color='#2E86AB'),
            yaxis2=dict(
                title='O₂ Saturation (%)',
                color='#2A9D8F',
                overlaying='y',
                side='right'
            ),
            yaxis3=dict(
                title='Heart Rate (bpm)',
                color='#E63946',
                overlaying='y',
                side='left',
                position=0.15
            ),
            height=400,
            showlegend=True
        )
        
        return fig.to_json()
    
    def _create_demo_comparison(self):
        """Create demo comparison visualization"""
        
        diseases = ['Normal', 'Pneumonia', 'Asthma', 'COPD']
        parameters = ['Crackles', 'Wheezing', 'Resp Rate', 'O₂ Sat', 'Cough']
        
        data = np.array([
            [0.1, 0.1, 20, 98, 0.1],    # Normal
            [0.9, 0.3, 28, 92, 0.8],    # Pneumonia
            [0.2, 0.9, 24, 96, 0.4],    # Asthma
            [0.3, 0.7, 22, 94, 0.6]     # COPD
        ])
        
        fig = go.Figure(data=go.Heatmap(
            z=data,
            x=parameters,
            y=diseases,
            colorscale='Viridis',
            colorbar=dict(title='Severity')
        ))
        
        fig.update_layout(
            title='Disease Characteristics Comparison',
            height=300
        )
        
        return fig.to_json()
    
    def _hex_to_rgb(self, hex_color):
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))