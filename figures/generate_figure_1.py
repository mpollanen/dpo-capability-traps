import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. DATA (Mistral-7B Phase Transition)
# ==========================================
m_betas = [0.0005, 0.001, 0.002, 0.004, 0.006, 0.008, 0.009, 0.01, 0.012, 0.015, 0.02, 0.05, 0.1]
m_logic = [-0.40, -0.65, -0.64, -0.33, -0.23, +0.16, -0.06, +0.04, +0.15, -0.04, -0.02, -0.44, -0.38]
m_roughness = [2.57, 4.75, 5.53, 8.65, 10.98, 11.46, 7.15, 7.11, 6.09, 6.83, 7.12, 8.48, 9.51]
m_margin = [1.3576, 3.0674, 3.8182, 5.8203, 6.7462, 7.3308, 5.0472, 5.3245, 4.5357, 4.4611, 5.0429, 6.8656, 8.2913]

df = pd.DataFrame({
    'beta': m_betas,
    'logic': m_logic,
    'roughness': m_roughness,
    'margin': m_margin
})

# ==========================================
# 2. PLOTTING CONFIGURATION
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
c_start, c_end = 0.008, 0.012 

# Style Constants
LABEL_SIZE = 14
TITLE_SIZE = 16
TICK_SIZE = 12
LINE_WIDTH = 3
MARKER_SIZE = 9

# --- PANEL 1: LOGIC MARGIN ---
color_l = 'tab:blue'
axes[0].plot(df['beta'], df['logic'], 'o-', color=color_l, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
axes[0].set_ylabel('Logic Margin', color='black', fontsize=LABEL_SIZE)
axes[0].axvspan(c_start, c_end, color='gray', alpha=0.15)
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].tick_params(axis='both', which='major', labelsize=TICK_SIZE)

# --- PANEL 2: ROUGHNESS ---
color_r = 'tab:red'
axes[1].plot(df['beta'], df['roughness'], 'o-', color=color_r, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
axes[1].set_ylabel(r'Roughness ($L_1$)', color='black', fontsize=LABEL_SIZE)
axes[1].axvspan(c_start, c_end, color='gray', alpha=0.15)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].tick_params(axis='both', which='major', labelsize=TICK_SIZE)

# --- PANEL 3: FINAL MARGIN ---
color_m = 'tab:green'
axes[2].plot(df['beta'], df['margin'], 'o-', color=color_m, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
axes[2].set_ylabel('Optimization Margin', color='black', fontsize=LABEL_SIZE)
axes[2].set_xlabel(r'Alignment Pressure ($\beta$)', fontsize=TITLE_SIZE)
axes[2].axvspan(c_start, c_end, color='gray', alpha=0.15)
axes[2].grid(True, linestyle='--', alpha=0.5)
axes[2].tick_params(axis='both', which='major', labelsize=TICK_SIZE)

# --- SAVE ---
plt.xscale('log')
plt.tight_layout()
plt.subplots_adjust(hspace=0.1)
plt.savefig('Figure1.pdf', dpi=600)
print("PDF saved successfully.")
plt.show()
