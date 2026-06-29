#!/usr/bin/env python3
"""
Main entry point for Work Schedule Optimization with Human Regulation Matching.

Usage:
    python main.py --mode train      # Train the model
    python main.py --mode schedule   # Generate optimal schedule
    python main.py --help            # Show help
"""

import argparse
import numpy as np
from datetime import datetime
import yaml

from src.data_generator import DataGenerator
from src.model import ScheduleOptimizerModel
from src.scheduler import WorkScheduleOptimizer
from src.utils import plot_regulation_profile, plot_schedule, export_schedule_report

def train_model(config_path='config/config.yaml'):
    """
    Train the schedule optimization model.
    """
    print("\n" + "="*80)
    print("TRAINING WORK SCHEDULE OPTIMIZER")
    print("="*80 + "\n")
    
    # Generate training data
    print("[1/4] Generating synthetic regulation data...")
    data_gen = DataGenerator(days=30)
    regulation_df = data_gen.generate_regulation_profile(days=30)
    print(f"✓ Generated {len(regulation_df)} hours of regulation data")
    
    # Create sequences
    print("\n[2/4] Creating training sequences...")
    X, y = data_gen.create_training_sequences(
        regulation_df, 
        sequence_length=24
    )
    print(f"✓ Created {len(X)} training sequences")
    
    # Split data
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    print(f"✓ Training set: {len(X_train)}, Validation set: {len(X_val)}")
    
    # Build and compile model
    print("\n[3/4] Building neural network model...")
    model = ScheduleOptimizerModel(config_path)
    model.compile()
    print("✓ Model compiled successfully")
    print("\nModel Architecture:")
    model.get_model_summary()
    
    # Train
    print("\n[4/4] Training model...")
    history = model.train(X_train, y_train, X_val, y_val)
    print("✓ Training complete")
    
    # Save model
    model.save('models/schedule_optimizer.h5')
    print("\n✓ Model saved to models/schedule_optimizer.h5")
    
    return model, regulation_df

def generate_schedule(model=None, regulation_df=None, config_path='config/config.yaml'):
    """
    Generate optimal work schedule.
    """
    print("\n" + "="*80)
    print("GENERATING OPTIMAL WORK SCHEDULE")
    print("="*80 + "\n")
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Use provided data or generate new
    if regulation_df is None:
        print("[1/3] Generating regulation profile...")
        data_gen = DataGenerator(days=7)
        regulation_df = data_gen.generate_regulation_profile(days=7)
        print(f"✓ Generated regulation profile (7 days)")
    else:
        print("[1/3] Using provided regulation profile")
    
    # Generate schedule
    print("\n[2/3] Calculating optimal work schedule...")
    scheduler = WorkScheduleOptimizer(
        regulation_df.groupby('hour_of_day').mean().reset_index(),
        model=model,
        config=config
    )
    schedule_df = scheduler.generate_optimal_schedule(
        datetime.now(),
        time_block_hours=2
    )
    print(f"✓ Generated 24-hour schedule")
    
    # Get recommendations
    print("\n[3/3] Generating recommendations...")
    recommendations = scheduler.get_recommendations(schedule_df)
    print("✓ Recommendations generated")
    
    # Display results
    print("\n" + "-"*80)
    print("SCHEDULE RECOMMENDATIONS")
    print("-"*80)
    print(f"Peak Performance Hours: {recommendations['best_deep_work_hours']}")
    print(f"Total Peak Hours: {recommendations['total_peak_hours']}")
    print(f"Average Focus Capacity: {recommendations['average_focus']:.2%}")
    print(f"Peak Energy Time: {recommendations['peak_energy_hour']:02d}:00")
    print(f"Recovery Hours: {recommendations['recovery_hours']}")
    
    print("\n" + "-"*80)
    print("HOURLY SCHEDULE")
    print("-"*80)
    print(schedule_df.to_string(index=False))
    
    # Export report
    export_schedule_report(schedule_df, recommendations)
    
    # Create visualizations
    print("\n[BONUS] Creating visualizations...")
    fig1 = plot_regulation_profile(regulation_df.groupby('hour_of_day').mean().reset_index())
    fig1.savefig('regulation_profile.png', dpi=150, bbox_inches='tight')
    print("✓ Saved regulation_profile.png")
    
    fig2 = plot_schedule(schedule_df)
    fig2.savefig('optimal_schedule.png', dpi=150, bbox_inches='tight')
    print("✓ Saved optimal_schedule.png")
    
    return schedule_df, recommendations

def main():
    parser = argparse.ArgumentParser(
        description='Work Schedule Optimization with Human Regulation Matching'
    )
    parser.add_argument(
        '--mode',
        choices=['train', 'schedule', 'full'],
        default='full',
        help='Mode to run: train (train model), schedule (generate schedule), full (both)'
    )
    parser.add_argument(
        '--config',
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    print("\n🧠 HUMAN REGULATION WORK SCHEDULE OPTIMIZER 🧠")
    print("Using TensorFlow Machine Learning\n")
    
    if args.mode in ['train', 'full']:
        model, reg_df = train_model(args.config)
    else:
        model, reg_df = None, None
    
    if args.mode in ['schedule', 'full']:
        schedule_df, recommendations = generate_schedule(model, reg_df, args.config)
    
    print("\n" + "="*80)
    print("✓ PROCESS COMPLETE")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
