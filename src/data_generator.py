import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler

class DataGenerator:
    """Generate synthetic circadian and regulation data."""
    
    def __init__(self, days=30, hours_per_day=24):
        self.days = days
        self.hours_per_day = hours_per_day
        self.scaler = MinMaxScaler()
    
    def generate_circadian_pattern(self, peak_hour=10, amplitude=0.5):
        """
        Generate circadian rhythm pattern for 24-hour cycle.
        
        Args:
            peak_hour: Hour of day with peak energy (0-23)
            amplitude: Strength of circadian effect (0-1)
        
        Returns:
            Array of 24 energy values
        """
        hours = np.arange(24)
        # Sinusoidal circadian rhythm
        circadian = np.sin(2 * np.pi * (hours - peak_hour) / 24)
        circadian = (circadian + 1) / 2  # Normalize to 0-1
        return amplitude * circadian + (1 - amplitude) * 0.5
    
    def generate_regulation_profile(self, days=30):
        """
        Generate multi-dimensional regulation profile.
        
        Dimensions:
        - Energy Level: Physical capacity
        - Focus Capacity: Mental concentration
        - Motivation: Drive and engagement
        - Physical Regulation: Body systems stability
        - Mental Regulation: Cognitive stability
        """
        hours_total = days * 24
        data = {}
        
        # Base circadian pattern
        base_circadian = self.generate_circadian_pattern(peak_hour=10)
        
        # Energy: correlates with circadian rhythm
        data['energy'] = np.tile(base_circadian, days)
        data['energy'] += np.random.normal(0, 0.05, hours_total)
        data['energy'] = np.clip(data['energy'], 0, 1)
        
        # Focus: peaks mid-morning and early evening
        focus_pattern = np.sin(2 * np.pi * np.arange(24) / 24)
        focus_pattern = np.maximum(focus_pattern * 0.7, 0)
        data['focus'] = np.tile(focus_pattern, days)
        data['focus'] += np.random.normal(0, 0.05, hours_total)
        data['focus'] = np.clip(data['focus'], 0, 1)
        
        # Motivation: gradually decreases through day
        motivation = 1 - (np.arange(24) / 24) * 0.3
        data['motivation'] = np.tile(motivation, days)
        data['motivation'] += np.random.normal(0, 0.05, hours_total)
        data['motivation'] = np.clip(data['motivation'], 0, 1)
        
        # Physical regulation: stable with daily cycles
        data['physical_reg'] = np.tile(base_circadian, days)
        data['physical_reg'] += np.random.normal(0, 0.03, hours_total)
        data['physical_reg'] = np.clip(data['physical_reg'], 0, 1)
        
        # Mental regulation: inverse of fatigue
        mental_reg = 1 - (np.arange(24) % 24) / 30
        data['mental_reg'] = np.tile(mental_reg, days)
        data['mental_reg'] += np.random.normal(0, 0.04, hours_total)
        data['mental_reg'] = np.clip(data['mental_reg'], 0, 1)
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.date_range(start='2024-01-01', periods=hours_total, freq='H')
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        
        return df
    
    def create_training_sequences(self, df, sequence_length=24):
        """
        Create sequences for training neural network.
        """
        features = ['energy', 'focus', 'motivation', 'physical_reg', 'mental_reg']
        X = []
        y = []
        
        for i in range(len(df) - sequence_length):
            X.append(df[features].iloc[i:i+sequence_length].values)
            y.append(df[features].iloc[i+sequence_length].values)
        
        return np.array(X), np.array(y)
    
    def get_sample_data(self, days=7):
        """Get sample regulation profile for testing."""
        return self.generate_regulation_profile(days=days)
