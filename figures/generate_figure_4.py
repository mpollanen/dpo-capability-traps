import matplotlib.pyplot as plt

# ==========================================
# 1. DATA
# ==========================================
hysteresis_labels = ['Path A\n(Direct)', 'Path B\n(Annealed)']
hysteresis_values = [0.29, -0.12]
hysteresis_err    = [0.15, 0.10]

# ==========================================
# 2. CONFIGURATION (STYLE)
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
# 3. PLOT GENERATION
# ==========================================
plt.figure(figsize=(6, 4.5))

# Create Bar Chart
plt.bar(hysteresis_labels, hysteresis_values, yerr=hysteresis_err, 
        color=['#1f77b4', '#ff7f0e'], capsize=10, alpha=0.9, width=0.6)

# Reference Line
plt.axhline(0, color='black', linestyle='--', alpha=0.5)

# Labels
plt.ylabel('Final Logic Capability')

# Annotation: Work Hardening
# Positioned at x=0.0 (Centered on 'Path A') and y=0.48 (Above error bars)
plt.annotate('Work Hardening\n' + r'($\Delta = -0.41$)', 
             xy=(1, -0.12),       # Arrow points to Path B value
             xytext=(0.0, 0.48),  # Text sits above Path A (x=0.0)
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, connectionstyle="arc3,rad=-0.2"),
             ha='center', fontsize=12)

# Limits
plt.ylim(-0.4, 0.6)

# Save
plt.tight_layout()
plt.savefig('Figure4_Hysteresis.pdf', dpi=600, bbox_inches='tight')
plt.show()


