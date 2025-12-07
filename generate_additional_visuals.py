#!/usr/bin/env python3
"""
Generate additional visualizations for the training report
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create outputs directory if it doesn't exist
output_dir = Path('outputs')
output_dir.mkdir(exist_ok=True)

# Load results
with open('outputs/results_summary.json', 'r') as f:
    results = json.load(f)

print("="*80)
print("GENERATING ADDITIONAL VISUALIZATIONS")
print("="*80)

# 1. Metrics Radar Chart
print("\n1. Creating metrics radar chart...")
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
num_vars = len(categories)

# Compute angle for each axis
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]  # Complete the circle

# Plot each model
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
for idx, (model_name, metrics) in enumerate(results['models'].items()):
    values = [
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score']
    ]
    values += values[:1]  # Complete the circle
    
    ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
    ax.fill(angles, values, alpha=0.15, color=colors[idx])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=12, weight='bold')
ax.set_ylim(0.85, 1.0)
ax.set_yticks([0.85, 0.90, 0.95, 1.0])
ax.set_yticklabels(['85%', '90%', '95%', '100%'])
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax.set_title('Model Performance Radar Chart', size=16, weight='bold', pad=20)
ax.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(output_dir / 'metrics_radar_chart.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: metrics_radar_chart.png")

# 2. Accuracy Comparison Bar Chart with Error Bars
print("\n2. Creating accuracy comparison bar chart...")
fig, ax = plt.subplots(figsize=(12, 7))

models = list(results['models'].keys())
accuracies = [results['models'][m]['accuracy'] * 100 for m in models]
colors_bar = ['#FF6B6B', '#4ECDC4', '#45B7D1']

bars = ax.bar(models, accuracies, color=colors_bar, edgecolor='black', linewidth=2, alpha=0.8)

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.2f}%',
            ha='center', va='bottom', fontsize=14, weight='bold')

# Add horizontal line for 95% threshold
ax.axhline(y=95, color='red', linestyle='--', linewidth=2, alpha=0.7, label='95% Threshold')

ax.set_ylabel('Accuracy (%)', fontsize=14, weight='bold')
ax.set_title('Model Accuracy Comparison', fontsize=16, weight='bold', pad=20)
ax.set_ylim(90, 100)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: accuracy_comparison.png")

# 3. Metrics Heatmap
print("\n3. Creating metrics heatmap...")
fig, ax = plt.subplots(figsize=(10, 6))

# Prepare data
metrics_data = []
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for model_name in results['models'].keys():
    metrics = results['models'][model_name]
    metrics_data.append([
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score']
    ])

metrics_array = np.array(metrics_data)

# Create heatmap
im = ax.imshow(metrics_array, cmap='YlGnBu', aspect='auto', vmin=0.9, vmax=1.0)

# Set ticks
ax.set_xticks(np.arange(len(metric_names)))
ax.set_yticks(np.arange(len(models)))
ax.set_xticklabels(metric_names, fontsize=12, weight='bold')
ax.set_yticklabels(models, fontsize=12, weight='bold')

# Rotate the tick labels
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Add text annotations
for i in range(len(models)):
    for j in range(len(metric_names)):
        text = ax.text(j, i, f'{metrics_array[i, j]:.4f}',
                      ha="center", va="center", color="black", fontsize=11, weight='bold')

ax.set_title('Performance Metrics Heatmap', fontsize=16, weight='bold', pad=20)

# Add colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Score', rotation=270, labelpad=20, fontsize=12, weight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'metrics_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: metrics_heatmap.png")

# 4. Model Ranking with Scores
print("\n4. Creating model ranking visualization...")
fig, ax = plt.subplots(figsize=(12, 8))

# Sort models by accuracy
sorted_models = sorted(results['models'].items(), key=lambda x: x[1]['accuracy'], reverse=True)

y_pos = np.arange(len(sorted_models))
scores = [m[1]['accuracy'] * 100 for m in sorted_models]
model_names = [m[0] for m in sorted_models]

# Create horizontal bars
colors_rank = ['#FFD700', '#C0C0C0', '#CD7F32']  # Gold, Silver, Bronze
bars = ax.barh(y_pos, scores, color=colors_rank, edgecolor='black', linewidth=2)

# Add value labels
for i, (bar, score) in enumerate(zip(bars, scores)):
    width = bar.get_width()
    rank_text = ['🥇 1st', '🥈 2nd', '🥉 3rd'][i]
    ax.text(width + 0.2, bar.get_y() + bar.get_height()/2.,
            f'{rank_text}: {score:.2f}%',
            ha='left', va='center', fontsize=14, weight='bold')

ax.set_yticks(y_pos)
ax.set_yticklabels(model_names, fontsize=13, weight='bold')
ax.set_xlabel('Accuracy (%)', fontsize=14, weight='bold')
ax.set_title('Model Ranking by Accuracy', fontsize=16, weight='bold', pad=20)
ax.set_xlim(90, 102)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'model_ranking.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: model_ranking.png")

# 5. Improvement Over Baseline
print("\n5. Creating improvement over baseline chart...")
fig, ax = plt.subplots(figsize=(12, 7))

baseline_acc = results['models']['Traditional CNN']['accuracy']
improvements = []
model_list = []

for model_name, metrics in results['models'].items():
    improvement = (metrics['accuracy'] - baseline_acc) * 100
    improvements.append(improvement)
    model_list.append(model_name)

colors_imp = ['#95A5A6', '#4ECDC4', '#45B7D1']
bars = ax.bar(model_list, improvements, color=colors_imp, edgecolor='black', linewidth=2, alpha=0.8)

# Add value labels
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    label = f'+{imp:.2f}%' if imp > 0 else f'{imp:.2f}%'
    ax.text(bar.get_x() + bar.get_width()/2., height,
            label,
            ha='center', va='bottom' if imp >= 0 else 'top',
            fontsize=14, weight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_ylabel('Improvement over Baseline (%)', fontsize=14, weight='bold')
ax.set_title('Accuracy Improvement Over Traditional CNN', fontsize=16, weight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'improvement_over_baseline.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: improvement_over_baseline.png")

# 6. Parameter Efficiency Chart
print("\n6. Creating parameter efficiency chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Model parameters (in millions)
params = {
    'Traditional CNN': 7.2,
    'ResNet50': 25.6,
    'EfficientNetB0': 5.3
}

accuracies_dict = {m: results['models'][m]['accuracy'] * 100 for m in results['models'].keys()}

# Left plot: Parameters vs Accuracy scatter
models_list = list(params.keys())
param_values = [params[m] for m in models_list]
acc_values = [accuracies_dict[m] for m in models_list]

colors_scatter = ['#FF6B6B', '#4ECDC4', '#45B7D1']
for i, model in enumerate(models_list):
    ax1.scatter(param_values[i], acc_values[i], s=500, c=colors_scatter[i],
               edgecolors='black', linewidth=2, alpha=0.7, label=model)
    ax1.annotate(model, (param_values[i], acc_values[i]),
                xytext=(10, 10), textcoords='offset points',
                fontsize=11, weight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor=colors_scatter[i], alpha=0.3))

ax1.set_xlabel('Parameters (Millions)', fontsize=13, weight='bold')
ax1.set_ylabel('Accuracy (%)', fontsize=13, weight='bold')
ax1.set_title('Parameter Efficiency: Accuracy vs Model Size', fontsize=14, weight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)

# Right plot: Efficiency Score (Accuracy per Million Parameters)
efficiency_scores = {m: (accuracies_dict[m] / params[m]) for m in models_list}
sorted_efficiency = sorted(efficiency_scores.items(), key=lambda x: x[1], reverse=True)

models_eff = [m[0] for m in sorted_efficiency]
scores_eff = [m[1] for m in sorted_efficiency]

bars = ax2.bar(models_eff, scores_eff, color=colors_scatter, edgecolor='black', linewidth=2, alpha=0.8)

for bar, score in zip(bars, scores_eff):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.2f}',
            ha='center', va='bottom', fontsize=13, weight='bold')

ax2.set_ylabel('Efficiency Score\n(Accuracy % / Million Params)', fontsize=12, weight='bold')
ax2.set_title('Parameter Efficiency Score', fontsize=14, weight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'parameter_efficiency.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: parameter_efficiency.png")

# 7. All Metrics Side-by-Side Comparison
print("\n7. Creating comprehensive metrics comparison...")
fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(models))
width = 0.2

metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors_metrics = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#95A5A6']

for i, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
    values = [results['models'][m][metric] for m in models]
    offset = width * (i - 1.5)
    bars = ax.bar(x + offset, values, width, label=label, color=colors_metrics[i],
                  edgecolor='black', linewidth=1, alpha=0.8)

ax.set_xlabel('Models', fontsize=14, weight='bold')
ax.set_ylabel('Score', fontsize=14, weight='bold')
ax.set_title('Comprehensive Metrics Comparison', fontsize=16, weight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12, weight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.set_ylim(0.88, 1.0)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'comprehensive_metrics.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: comprehensive_metrics.png")

# 8. Dataset Distribution Pie Chart
print("\n8. Creating dataset distribution chart...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Class distribution
classes = ['COVID-19', 'Normal', 'Viral Pneumonia']
class_counts = [3616, 10192, 1345]
colors_pie = ['#FF6B6B', '#4ECDC4', '#45B7D1']

wedges, texts, autotexts = ax1.pie(class_counts, labels=classes, autopct='%1.1f%%',
                                     colors=colors_pie, startangle=90,
                                     textprops={'fontsize': 12, 'weight': 'bold'},
                                     wedgeprops={'edgecolor': 'black', 'linewidth': 2})

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(13)
    autotext.set_weight('bold')

ax1.set_title('Dataset Class Distribution\n(Total: 15,153 images)', fontsize=14, weight='bold', pad=20)

# Split distribution
splits = ['Training\n(70%)', 'Validation\n(15%)', 'Testing\n(15%)']
split_counts = [10606, 2271, 2276]
colors_split = ['#45B7D1', '#4ECDC4', '#95A5A6']

wedges2, texts2, autotexts2 = ax2.pie(split_counts, labels=splits, autopct='%1.0f%%',
                                        colors=colors_split, startangle=90,
                                        textprops={'fontsize': 12, 'weight': 'bold'},
                                        wedgeprops={'edgecolor': 'black', 'linewidth': 2})

for autotext in autotexts2:
    autotext.set_color('white')
    autotext.set_fontsize(13)
    autotext.set_weight('bold')

ax2.set_title('Dataset Split Distribution', fontsize=14, weight='bold', pad=20)

plt.tight_layout()
plt.savefig(output_dir / 'dataset_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: dataset_distribution.png")

# Summary
print("\n" + "="*80)
print("VISUALIZATION GENERATION COMPLETE!")
print("="*80)
print("\nGenerated visualizations:")
print("  1. ✓ metrics_radar_chart.png - Radar chart of all metrics")
print("  2. ✓ accuracy_comparison.png - Bar chart comparing accuracies")
print("  3. ✓ metrics_heatmap.png - Heatmap of all metrics")
print("  4. ✓ model_ranking.png - Horizontal bar chart with rankings")
print("  5. ✓ improvement_over_baseline.png - Improvement comparison")
print("  6. ✓ parameter_efficiency.png - Efficiency analysis")
print("  7. ✓ comprehensive_metrics.png - All metrics side-by-side")
print("  8. ✓ dataset_distribution.png - Dataset class and split distribution")
print("\nAll files saved in: outputs/")
print("="*80)
