import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# PARAMETER DEFINITION
# =============================================================================

# Population parameters
N = 1_860_000.0
mu = 0.1
gamma_param = 0.005
theta = 0.1
beta = 0.556
Pi = 186_000.0
omega = 0.85
rho = 0.25

# Disease progression parameters
kappa1, kappa2, kappa3 = 0.16, 0.81, 0.72
alpha, sigma, delta, phi, tau, varepsilon = 0.5, 0.981, 0.099, 0.57, 0.9, 0.0099

# Initial conditions
S0, V0 = 600000., 350000.
N0 = S0 + V0  # Disease-free equilibrium total population


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def compute_rate_constants(u3, u4, u5):
    """Compute k1, k2, k3, k4 rate constants"""
    k1 = mu + tau * alpha * (1 + u3)
    k2 = mu + sigma * (1 + u4)
    k3 = mu + phi + delta * (1 + u4)
    k4 = mu + gamma_param + varepsilon * (1 + u5)
    return k1, k2, k3, k4


def compute_bifurcation_parameter(u1, u2, u3, u4, u5):
    """Compute β* - the bifurcation parameter"""
    k1, k2, k3, k4 = compute_rate_constants(u3, u4, u5)

    numerator = theta + mu + omega * (1 + u2)

    denominator_term1 = 1 / k1
    denominator_term2 = (kappa1 * tau * alpha * (1 + u3)) / (k1 * k2)
    denominator_term3 = (kappa2 * (1 - tau) * alpha) / (k1 * k3)
    denominator_term4 = (kappa3 * phi * (1 - tau) * alpha) / (k1 * k3 * k4)

    denominator = (1 - u1) * (theta + mu) * (denominator_term1 + denominator_term2 +
                                             denominator_term3 + denominator_term4)

    beta_star = numerator / denominator
    return beta_star


def compute_coefficients(u1, u2, u3, u4, u5):
    """Compute bifurcation coefficients a and b"""
    beta_star = compute_bifurcation_parameter(u1, u2, u3, u4, u5)
    k1, k2, k3, k4 = compute_rate_constants(u3, u4, u5)

    # Helper constants
    C = (1 - u1) * beta_star * (S0 / N0)
    A = k1 / C
    B = (1 + (tau * alpha * (1 + u3)) / k2 +
         ((1 - tau) * alpha) / k3 +
         (phi * (1 - tau) * alpha) / (k3 * k4))

    # Coefficient b
    b = (1 - u1) * (S0 / N0) * (k1 / C)

    # Coefficient a
    bracket1_part1 = (theta + mu) / (mu * (theta + mu + omega * (1 + u2)) * N0)

    bracket1_part2 = (sigma * (1 + u4) * tau * alpha * (1 + u3) / k2 +
                      delta * (1 + u4) * (1 - tau) * alpha / k3 +
                      varepsilon * (1 + u5) * phi * (1 - tau) * alpha / (k3 * k4))

    bracket1 = bracket1_part1 * (k1 - (rho / (mu + rho)) * bracket1_part2)

    a = 2 * (1 - u1) * beta_star * A * (-bracket1 - (S0 / (N0 ** 2)) * B)

    return beta_star, a, b


# ============================================================================
# SCENARIO ANALYSIS
# ============================================================================

# Scenario 1: Without additional controls (baseline interventions exist)
u1_no, u2_no, u3_no, u4_no, u5_no = 0.0, 0.0, 0.0, 0.0, 0.0

# Scenario 2: With additional controls
u1_with, u2_with, u3_with, u4_with, u5_with = 0.5, 0.3, 0.4, 0.3, 0.2

# Compute results
beta_star_no, a_no, b_no = compute_coefficients(u1_no, u2_no, u3_no, u4_no, u5_no)
beta_star_with, a_with, b_with = compute_coefficients(u1_with, u2_with, u3_with, u4_with, u5_with)

# Calculate reproduction numbers
Re = beta / beta_star_no  # Effective reproduction number (without additional controls)
Rc = beta / beta_star_with  # Controlled reproduction number (with additional controls)

# Display numerical results
print("=" * 90)
print("BIFURCATION ANALYSIS RESULTS - HPV MODEL")
print("=" * 90)
print(f"\n{'Parameter':<25} {'Baseline Scenario':<30} {'With Controls':<30}")
print("-" * 90)
print(f"{'β* (bifurcation parameter)':<25} {beta_star_no:<30.6f} {beta_star_with:<30.6f}")
print(f"{'a (bifurcation coefficient)':<25} {a_no:<30.6f} {a_with:<30.6f}")
print(f"{'b (bifurcation coefficient)':<25} {b_no:<30.6f} {b_with:<30.6f}")
print(f"{'Rₑ (effective rep. number)':<25} {Re:<30.3f} {'—':<30}")
print(f"{'R_c (controlled rep. number)':<25} {'—':<30} {Rc:<30.3f}")
print(f"{'Bifurcation type':<25} {'Forward' if a_no < 0 else 'Backward':<30} {'Forward' if a_with < 0 else 'Backward':<30}")
print("=" * 90)

# ============================================================================
# BIFURCATION DIAGRAM WITH ORIGIN AT (0,0) AND CENTRALIZED LABELS
# ============================================================================

# Create figure with adjusted size for better label placement
fig, ax = plt.subplots(figsize=(12, 8))

# Generate R values (start from 0 to include origin)
R_values = np.linspace(0, 2.5, 500)

# Disease-free equilibrium
DFE = np.zeros_like(R_values)

# Endemic equilibrium - forward bifurcation model (with safe division)
EE_stable = np.zeros_like(R_values)
mask = R_values > 1
# Safe computation only where R > 1
EE_stable[mask] = 0.35 * (1 - 1 / R_values[mask] ** 1.5)

# Plot equilibria
ax.plot(R_values, DFE, 'g-', linewidth=2.5, label='Disease-free equilibrium (stable)')
ax.plot(R_values[mask], EE_stable[mask], 'r-', linewidth=2.5, label='Endemic equilibrium (stable)')

# Mark bifurcation point
ax.plot(1, 0, 'ko', markersize=10, label='Bifurcation point (R = 1)')

# Add vertical line at R=1
ax.axvline(x=1, color='k', linestyle=':', alpha=0.7, linewidth=1.5)

# Add vertical lines for actual reproduction numbers
ax.axvline(x=Re, color='blue', linestyle='--', linewidth=2.5,
           label=f'Baseline: Rₑ = {Re:.3f}')
ax.axvline(x=Rc, color='red', linestyle='--', linewidth=2.5,
           label=f'With controls: R_c = {Rc:.3f}')

# Add shaded region for disease elimination zone
ax.axvspan(0, 1, alpha=0.15, color='green', label='Disease elimination zone (R < 1)')

# Set axis limits to include origin
ax.set_xlim(0, 2.2)
ax.set_ylim(0, 0.4)

# Configure spines to cross at origin
ax.spines['left'].set_position('zero')
ax.spines['bottom'].set_position('zero')
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# Move ticks to match origin
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# Set custom ticks
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])

# Labels with centralized positioning
ax.set_xlabel(r'Reproduction Number ($R$)', fontsize=14, fontweight='bold')
ax.set_ylabel('Infection Prevalence', fontsize=14, fontweight='bold')

# Position labels centrally along the axes
ax.xaxis.set_label_coords(0.5, -0.05)  # Centered horizontally below x-axis
ax.yaxis.set_label_coords(-0.05, 0.5)  # Centered vertically left of y-axis

# Add grid
ax.grid(True, alpha=0.3, linestyle='--')

# Optimize legend placement - let matplotlib choose best position
ax.legend(loc='best', fontsize=10, framealpha=0.95)

# Add title if desired (commented out as per previous version)
# ax.set_title('Bifurcation Diagram: HPV Model', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('hpv_bifurcation_diagram_final.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Final bifurcation diagram saved as 'hpv_bifurcation_diagram_final.png'")
print("   - Origin at (0,0)")
print("   - Centered axis labels")
print("   - Optimized legend placement")