import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Set up LaTeX-style plotting
rcParams['font.family'] = 'serif'
rcParams['font.size'] = 12
rcParams['text.usetex'] = False
rcParams['axes.facecolor'] = 'white'
rcParams['figure.facecolor'] = 'white'
rcParams['axes.edgecolor'] = 'black'
rcParams['axes.grid'] = True
rcParams['grid.alpha'] = 0.3
rcParams['grid.color'] = '#cccccc'

# YOUR EXACT PARAMETERS
N = 1860000.0
mu = 0.1
gamma_param = 0.005
theta = 0.1
beta = 0.556
kappa1, kappa2, kappa3 = 0.16, 0.81, 0.72
alpha, sigma, delta, phi, tau, varepsilon = 0.5, 0.981, 0.099, 0.57, 0.9, 0.0099
Pi, omega, rho = 186000.0, 0.85, 0.25

# YOUR EXACT INITIAL CONDITIONS
S0, V0, Ia0, As0, Is0, Ic0, R0 = 600000., 350000., 250000., 240000., 220000., 200000., 0.0


def compute_k_values(u3=0, u4=0, u5=0):
    """Compute k parameters with control functions"""
    k1 = mu + tau * alpha * (1 + u3)
    k2 = mu + sigma * (1 + u4)
    k3 = mu + phi + delta * (1 + u4)
    k4 = mu + gamma_param + varepsilon * (1 + u5)
    return k1, k2, k3, k4


def Rc(u1, u2, u3, u4, u5):
    """Compute controlled reproduction number R_c with all control functions"""
    k1, k2, k3, k4 = compute_k_values(u3, u4, u5)

    term1 = 1 / k1
    term2 = (kappa1 * tau * alpha * (1 + u3)) / (k1 * k2)
    term3 = (kappa2 * (1 - tau) * alpha) / (k1 * k3)
    term4 = (kappa3 * phi * (1 - tau) * alpha) / (k1 * k3 * k4)

    bracket = term1 + term2 + term3 + term4
    prefactor = ((1 - u1) * beta * (theta + mu)) / (theta + mu + omega * (1 + u2))

    return prefactor * bracket


# Compute baseline R_c with all controls at zero
R_c_baseline = Rc(0, 0, 0, 0, 0)

print("=" * 80)
print("HPV TRANSMISSION AND CERVICAL CANCER PROGRESSION MODEL")
print("=" * 80)
print(f"Baseline R_c (all u_i = 0): {R_c_baseline:.4f}")
print("=" * 80)

# Create variations for plotting
control_range = np.linspace(0, 0.9, 100)

# Analyze individual control measures (keeping others at zero)
Rc_u1 = [Rc(u, 0, 0, 0, 0) for u in control_range]  # Vary education only
Rc_u2 = [Rc(0, u, 0, 0, 0) for u in control_range]  # Vary prophylactic vaccination only
Rc_u3 = [Rc(0, 0, u, 0, 0) for u in control_range]  # Vary early screening only
Rc_u4 = [Rc(0, 0, 0, u, 0) for u in control_range]  # Vary therapeutic vaccination only
Rc_u5 = [Rc(0, 0, 0, 0, u) for u in control_range]  # Vary cancer treatment only

# Set y-axis limits to show R=1 threshold clearly and position curves higher
y_min = 0
y_max = 1.2  # Set to 1.2 to clearly show R=1 threshold with some headroom

print(f"\nR_c baseline = {R_c_baseline:.4f}")
print(f"R_c at u=0.9 for u1: {Rc_u1[-1]:.4f}")
print(f"R_c at u=0.9 for u2: {Rc_u2[-1]:.4f}")
print(f"R_c at u=0.9 for u3: {Rc_u3[-1]:.4f}")
print(f"R_c at u=0.9 for u4: {Rc_u4[-1]:.4f}")
print(f"R_c at u=0.9 for u5: {Rc_u5[-1]:.4f}")

# Create a summary figure
fig, ax = plt.subplots(1, 1, figsize=(12, 8))
#fig.suptitle('Summary: Comparative Effect of Control Functions on Reproduction Number', fontsize=16, fontweight='bold')

ax.set_facecolor('white')
ax.set_xlim([0, 0.9])
ax.set_ylim([y_min, y_max])

# Plot R=1 threshold with high visibility
ax.axhline(y=1, color='black', linestyle='-', linewidth=3, alpha=1.0, label='Elimination threshold (R=1)')

# Plot baseline
ax.axhline(y=R_c_baseline, color='red', linestyle='--', linewidth=2.5,
           label=f'Baseline R_c (all u_i=0) = {R_c_baseline:.2f}')

# Fill elimination zone
ax.fill_between(control_range, 0, 1, alpha=0.15, color='green', label='Elimination zone (R<1)')

# Plot all control functions with higher position (they are naturally at 0.26 and below)
ax.plot(control_range, Rc_u1, 'b-', linewidth=3, label=r'$u_1$: Education')
ax.plot(control_range, Rc_u2, 'r-', linewidth=3, label=r'$u_2$: Prophylactic vaccination')
ax.plot(control_range, Rc_u3, 'g-', linewidth=3, label=r'$u_3$: Screening')
ax.plot(control_range, Rc_u4, 'orange', linewidth=3, label=r'$u_4$: Therapeutic vaccination')
ax.plot(control_range, Rc_u5, 'purple', linewidth=3, label=r'$u_5$: Cancer treatment')

ax.set_xlabel('Control Function Intensity', fontsize=14)
ax.set_ylabel('Reproduction Number', fontsize=14)
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3, linestyle='-', color='#cccccc')

# Position spines at origin
ax.spines['left'].set_position(('data', 0))
ax.spines['bottom'].set_position(('data', 0))
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')
ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.5)

# Add only baseline annotation (no percentage annotations on graph)
ax.text(0.02, 1.1, f'Baseline R_c = {R_c_baseline:.2f}',
        fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

# Add note that curves are below threshold
#ax.text(0.5, 0.9, 'All control functions operate in elimination zone (R < 1)',
        #fontsize=12, ha='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

plt.tight_layout()
plt.savefig('hpv_control_summary.png', dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

print("\n" + "=" * 80)
print("SUMMARY: Percentage Reduction from Baseline at Maximum Intensity (u=0.9)")
print("=" * 80)
print(f"Education (u1): {(1 - Rc_u1[-1] / R_c_baseline) * 100:.1f}%")
print(f"Prophylactic Vaccination (u2): {(1 - Rc_u2[-1] / R_c_baseline) * 100:.1f}%")
print(f"Early Screening (u3): {(1 - Rc_u3[-1] / R_c_baseline) * 100:.1f}%")
print(f"Therapeutic Vaccination (u4): {(1 - Rc_u4[-1] / R_c_baseline) * 100:.1f}%")
print(f"Cancer Treatment (u5): {(1 - Rc_u5[-1] / R_c_baseline) * 100:.1f}%")
print("=" * 80)