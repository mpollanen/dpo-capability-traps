import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. EMBEDDED DATA
# ==========================================

# Beta values (Alignment Pressure)
betas = [0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.05]

# Panel 1: GSM8K Accuracy (Benchmark)
gsm8k_acc = [np.nan, 0.3167, 0.3200, 0.3400, 0.3467, 0.3767, 0.3567]

# Panel 2: Logic Score (Capability)
logic_score = [-0.2982, -0.0521, 0.0990, -0.0365, -0.0625, -0.3333, -0.1771]

# Panel 3: EID (Geometry/Structure)
eid_values = [8.026, 18.245, 24.089, 18.365, 18.099, 17.012, 20.481]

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
# 3. GENERATE FIGURE
# ==========================================
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 10))

# Define the "Dissociation Zone"
z_start, z_end = 0.01, 0.02

# --- PANEL 1: GSM8K (The Benchmark) ---
ax1.plot(betas, gsm8k_acc, marker='o', color='#d62728', linewidth=2, label='GSM8K Accuracy')
ax1.axvspan(z_start, z_end, color='gray', alpha=0.2, label='Dissociation Zone')
ax1.set_ylabel('GSM8K Accuracy', fontweight='bold', color='#d62728')
ax1.tick_params(axis='y', labelcolor='#d62728')
ax1.grid(True, linestyle='--', alpha=0.5)
# Smaller legend font size
ax1.legend(loc='upper left', framealpha=0.9, fontsize=12)

# --- PANEL 2: LOGIC (The Capability) ---
ax2.plot(betas, logic_score, marker='o', color='#1f77b4', linewidth=2, label='Logic Probes')
ax2.axvspan(z_start, z_end, color='gray', alpha=0.2)
ax2.set_ylabel('Logic Score', fontweight='bold', color='#1f77b4')
ax2.tick_params(axis='y', labelcolor='#1f77b4')
ax2.grid(True, linestyle='--', alpha=0.5)
# Smaller legend font size
ax2.legend(loc='upper left', framealpha=0.9, fontsize=12)

# --- PANEL 3: EID (The Structure) ---
ax3.plot(betas, eid_values, marker='o', color='#9467bd', linewidth=2, label='EID (Geometry)')
ax3.axvspan(z_start, z_end, color='gray', alpha=0.2)
ax3.set_ylabel('EID', fontweight='bold', color='#9467bd')
ax3.tick_params(axis='y', labelcolor='#9467bd')
ax3.grid(True, linestyle='--', alpha=0.5)
# Smaller legend font size
ax3.legend(loc='upper left', framealpha=0.9, fontsize=12)

# Axis Formatting
ax3.set_xlabel(r'Alignment Pressure $\beta$')
ax3.set_xscale('log')
ax3.set_xticks(betas)
ax3.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax3.minorticks_off()

# Save as PDF
plt.tight_layout()
plt.savefig('Figure3.pdf', dpi=600, bbox_inches='tight')
print("PDF generated successfully: Figure3.pdf")
plt.show()
