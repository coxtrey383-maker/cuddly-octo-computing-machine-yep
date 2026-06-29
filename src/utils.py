import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def plot_regulation_profile(df, figsize=(14, 8)):
    """
    Visualize regulation profile over time.
    
    Args:
        df: DataFrame with regulation metrics
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Human Regulation Profile Analysis', fontsize=16, fontweight='bold')
    
    # Energy over time
    axes[0, 0].plot(df['hour_of_day'], df['energy'], marker='o', linewidth=2)
    axes[0, 0].set_title('Energy Level Throughout Day')
    axes[0, 0].set_xlabel('Hour of Day')
    axes[0, 0].set_ylabel('Energy (0-1)')
    axes[0, 0].grid(alpha=0.3)
    
    # Focus capacity
    axes[0, 1].plot(df['hour_of_day'], df['focus'], marker='s', color='green', linewidth=2)
    axes[0, 1].set_title('Focus Capacity Throughout Day')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Focus (0-1)')
    axes[0, 1].grid(alpha=0.3)
    
    # Physical and Mental Regulation
    axes[1, 0].plot(df['hour_of_day'], df['physical_reg'], marker='^', label='Physical', linewidth=2)
    axes[1, 0].plot(df['hour_of_day'], df['mental_reg'], marker='v', label='Mental', linewidth=2)
    axes[1, 0].set_title('Regulation Stability')
    axes[1, 0].set_xlabel('Hour of Day')
    axes[1, 0].set_ylabel('Regulation (0-1)')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Motivation over time
    axes[1, 1].plot(df['hour_of_day'], df['motivation'], marker='d', color='purple', linewidth=2)
    axes[1, 1].set_title('Motivation Throughout Day')
    axes[1, 1].set_xlabel('Hour of Day')
    axes[1, 1].set_ylabel('Motivation (0-1)')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_schedule(schedule_df, figsize=(14, 8)):
    """
    Visualize optimal work schedule.
    
    Args:
        schedule_df: DataFrame from WorkScheduleOptimizer.generate_optimal_schedule
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color map for activities
    colors = {
        'Deep Work': '#2ecc71',
        'Standard Work': '#3498db',
        'Administrative': '#f39c12',
        'Break/Recovery': '#e74c3c'
    }
    
    # Plot suitability scores with activity colors
    for idx, row in schedule_df.iterrows():
        color = colors.get(row['activity'], '#95a5a6')
        ax.bar(row['hour'], row['suitability_score'], color=color, alpha=0.7, edgecolor='black')
    
    ax.axhline(y=0.6, color='r', linestyle='--', alpha=0.5, label='Deep Work Threshold')
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Work Suitability Score', fontsize=12)
    ax.set_title('Optimal Daily Work Schedule Based on Regulation Profile', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, axis='y')
    
    # Create legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color, edgecolor='black', label=activity) 
                       for activity, color in colors.items()]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    return fig

def export_schedule_report(schedule_df, recommendations, output_file='schedule_report.txt'):
    """
    Export schedule and recommendations to text file.
    
    Args:
        schedule_df: DataFrame with schedule
        recommendations: Dictionary with recommendations
        output_file: Output file path
    """
    with open(output_file, 'w') as f:
        f.write('="' * 40 + '\n')
        f.write('PERSONALIZED WORK SCHEDULE REPORT\n')
        f.write('=' * 80 + '\n\n')
        
        f.write('RECOMMENDATIONS\n')
        f.write('-' * 80 + '\n')
        f.write(f"Peak Performance Hours: {recommendations['best_deep_work_hours']}\n")
        f.write(f"Total Peak Hours Available: {recommendations['total_peak_hours']}\n")
        f.write(f"Average Focus Capacity: {recommendations['average_focus']:.2%}\n")
        f.write(f"Peak Energy Hour: {recommendations['peak_energy_hour']:02d}:00\n")
        f.write(f"Recommended Recovery Hours: {recommendations['recovery_hours']}\n\n")
        
        f.write('HOURLY SCHEDULE\n')
        f.write('-' * 80 + '\n')
        f.write(schedule_df.to_string(index=False))
    
    print(f"Report exported to {output_file}")
