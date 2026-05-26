import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. DATA (Susceptibility / Variance)
# ==========================================
# Variance data computed near the critical window
mistral_var_x = [0.006, 0.008, 0.009, 0.01, 0.012, 0.015, 0.02]
mistral_var_y = [0.0197, 0.0060, 0.0077, 0.0071, 0.0108, 0.0014, 0.0062]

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

# Plot with Circle markers ('o--') instead of diamonds
plt.plot(mistral_var_x, mistral_var_y, 'o--', color='purple', markersize=9, label='Seed Variance')

# Axes Configuration
plt.xscale('log')
plt.xlabel(r'Alignment Pressure $\beta$')
plt.ylabel(r'Logic Variance ($\sigma^2$)')

# Vertical line for critical point
plt.axvline(0.006, color='gray', linestyle=':', alpha=0.8)
plt.text(0.0065, 0.018, 'Critical\nNucleation', color='purple', ha='left', fontsize=12)

# Grid and Final Touch
plt.grid(True, which='major', linestyle='--', alpha=0.3)

# Save as PDF at 600 DPI
output_filename = 'Figure2.pdf'
plt.savefig(output_filename, dpi=600, bbox_inches='tight', format='pdf')
plt.close()

print(f"Successfully generated {output_filename}")
