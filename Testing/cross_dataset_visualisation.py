import matplotlib.pyplot as plt
import numpy as np

# Provided Data
datasets = ['LSP', 'Mocap', 'Mocap-Intense']

values = {
    'MoveNet': [66.40, 84.28, 87.95],
    'Detectron2': [61.20, 83.63, 81.48],
    'YOLOv8': [57.08, 81.12, 79.48],
    'Lightweight OpenPose': [53.40, 61.82, 64.83],
    'BlazePose': [52.84, 89.38, 90.83],
    'MediaPipe': [48.68, 84.31, 82.92],
    'OpenPose': [46.92, 85.33, 84.49]

}

# Compute avg, max, and min for each model
statistics = {}
for model, vals in values.items():
    statistics[model] = {
        'avg': np.mean(vals),
        'max': np.max(vals),
        'min': np.min(vals)
    }

# Extract error differences from average value
errors = [(statistics[model]['avg'] - statistics[model]['min'], 
           statistics[model]['max'] - statistics[model]['avg']) for model in statistics]

# Separate positive and negative errors
lower_errors = [err[0] for err in errors]
upper_errors = [err[1] for err in errors]

# Plotting
models = list(statistics.keys())
avg_values = [statistics[model]['avg'] for model in models]

x = np.arange(len(models))

fig, ax = plt.subplots(figsize=(12, 8))

# Using errorbar
ax.errorbar(models, avg_values, yerr=[lower_errors, upper_errors], fmt='o', 
            color='blue', ecolor='black', elinewidth=2, capsize=5)

# Annotate values
for i, model in enumerate(models):
    ax.annotate(f"Avg: {avg_values[i]:.2f}", (x[i], avg_values[i]), textcoords="offset points", xytext=(30,0), ha='center', va='center', fontsize=8)
    ax.annotate(f"Max: {statistics[model]['max']:.2f}", (x[i], avg_values[i] + upper_errors[i]), textcoords="offset points", xytext=(0,5), ha='center', fontsize=8, color='green')
    ax.annotate(f"Min: {statistics[model]['min']:.2f}", (x[i], avg_values[i] - lower_errors[i]), textcoords="offset points", xytext=(0,-10), ha='center', fontsize=8, color='red')

# Customize the plot
ax.set_xlabel('Models')
ax.set_ylabel('Values')
ax.set_title('Error Bars for Pose Estimation Models')
plt.xticks(rotation=45)

# Display
plt.tight_layout()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.show()
