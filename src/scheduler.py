import numpy as np
import pandas as pd
from datetime import datetime, timedelta

class WorkScheduleOptimizer:
    """Optimize work schedule based on regulation patterns."""
    
    def __init__(self, regulation_df, model=None, config=None):
        """
        Args:
            regulation_df: DataFrame with regulation profiles
            model: Trained TensorFlow model
            config: Configuration dictionary
        """
        self.regulation_df = regulation_df
        self.model = model
        self.config = config or {}
    
    def calculate_work_suitability(self, hour, regulation_values):
        """
        Calculate suitability score for work at given hour.
        
        Args:
            hour: Hour of day (0-23)
            regulation_values: Dict with regulation metrics
        
        Returns:
            Suitability score (0-1)
        """
        energy_weight = 0.4
        focus_weight = 0.4
        wellbeing_weight = 0.2
        
        # Weighted combination of regulation factors
        score = (
            energy_weight * regulation_values.get('energy', 0) +
            focus_weight * regulation_values.get('focus', 0) +
            wellbeing_weight * (
                (regulation_values.get('physical_reg', 0) + 
                 regulation_values.get('mental_reg', 0)) / 2
            )
        )
        
        return min(score, 1.0)
    
    def generate_optimal_schedule(self, day_date, time_block_hours=2):
        """
        Generate optimal work schedule for a day.
        
        Args:
            day_date: Date to schedule
            time_block_hours: Duration of each work block
        
        Returns:
            DataFrame with hourly schedule and recommendations
        """
        schedule = []
        focus_threshold = 0.6
        
        for hour in range(24):
            # Get regulation values for this hour
            hour_data = self.regulation_df[
                self.regulation_df['hour_of_day'] == hour
            ].iloc[0] if len(self.regulation_df[self.regulation_df['hour_of_day'] == hour]) > 0 else None
            
            if hour_data is None:
                continue
            
            regulation_vals = {
                'energy': hour_data.get('energy', 0.5),
                'focus': hour_data.get('focus', 0.5),
                'physical_reg': hour_data.get('physical_reg', 0.5),
                'mental_reg': hour_data.get('mental_reg', 0.5),
            }
            
            suitability = self.calculate_work_suitability(hour, regulation_vals)
            
            # Determine activity type
            if suitability >= focus_threshold:
                activity = 'Deep Work'
                priority = 'High'
            elif suitability >= 0.4:
                activity = 'Standard Work'
                priority = 'Medium'
            elif suitability >= 0.25:
                activity = 'Administrative'
                priority = 'Low'
            else:
                activity = 'Break/Recovery'
                priority = 'Rest'
            
            schedule.append({
                'hour': hour,
                'time': f"{hour:02d}:00",
                'activity': activity,
                'priority': priority,
                'suitability_score': round(suitability, 3),
                'energy': round(regulation_vals['energy'], 3),
                'focus': round(regulation_vals['focus'], 3),
                'physical_reg': round(regulation_vals['physical_reg'], 3),
                'mental_reg': round(regulation_vals['mental_reg'], 3),
            })
        
        return pd.DataFrame(schedule)
    
    def get_recommendations(self, schedule_df):
        """
        Generate recommendations based on schedule.
        
        Args:
            schedule_df: DataFrame from generate_optimal_schedule
        
        Returns:
            Dictionary with recommendations
        """
        deep_work_hours = schedule_df[schedule_df['activity'] == 'Deep Work']['hour'].tolist()
        
        recommendations = {
            'best_deep_work_hours': deep_work_hours,
            'total_peak_hours': len(deep_work_hours),
            'average_focus': schedule_df['focus'].mean(),
            'peak_energy_hour': schedule_df.loc[schedule_df['energy'].idxmax(), 'hour'],
            'recovery_hours': schedule_df[schedule_df['activity'] == 'Break/Recovery']['hour'].tolist(),
        }
        
        return recommendations
