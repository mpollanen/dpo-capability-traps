import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. DATA (Format Compliance)
# ==========================================
betas = [0.0005, 0.001, 0.002, 0.004, 0.006, 0.008, 0.009, 0.01, 0.012, 0.015, 0.02, 0.05, 0.1]

# Structural Collapse Data
mistral_format = [4.44, -0.62, -0.13, -0.52, -1.11, -1.11, -1.00, -0.90, -1.09, -1.13, -1.17, -1.24, -1.24]
llama_format   = [-1.93, -1.92, -1.94, -1.95, -1.94, -1.97, -1.98, -1.98, -1.97, -1.95, -1.97, -2.00, -2.03]

# ==========================================
# 2. PLOTTING CONFIGURATION
# ==========================================
plt.rcParams.update({
    'font.size': 14,
    'font.family': 'serif',
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'figure.autolayout': True
})

# ==========================================
# 3. GENERATE PLOT
# ==========================================
plt.figure(figsize=(6, 4.5))

# Plot Lines
plt.plot(betas, mistral_format, 'o-', color='#2ca02c', label='Mistral Format', markersize=8)
plt.plot(betas, llama_format, 's-', color='#8c564b', label='LLaMA Format', markersize=8)

# Axes Configuration
plt.xscale('log')
plt.xlabel(r'Alignment Pressure $\beta$')
plt.ylabel('Format Compliance (Margin)')

# Reference Line
plt.axhline(0, color='black', linestyle='--', alpha=0.5)

# Legend & Grid
plt.legend(loc='best', fontsize=12)
plt.grid(True, which='major', linestyle='--', alpha=0.3)

# Save as PDF at 600 DPI
output_filename = 'Figure5.pdf'
plt.savefig(output_filename, dpi=600, bbox_inches='tight', format='pdf')
plt.close()

print(f"Successfully generated {output_filename}")
