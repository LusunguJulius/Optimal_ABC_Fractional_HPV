# ============================================================
# abc_abm_focp_hpv_fbsn_full_rectified_with_sensitivity.py
# Full ABM–ABC Predictor–Corrector + FBSM with Local Sensitivity Analysis
# ============================================================

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from math import gamma
import time
import pandas as pd

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# ------------------ Model parameters ------------------
N = 1_860_000.0
mu = 0.1
gamma_param = 0.005
theta = 0.1
beta = 0.556
kappa1, kappa2, kappa3 = 0.16, 0.81, 0.72
alpha, sigma, delta, phi, tau, varepsilon = 0.5, 0.981, 0.099, 0.57, 0.9, 0.0099
Pi, omega, rho = 186_000.0, 0.85, 0.25

# Initial conditions
S0, V0, Ia0, As0, Is0, Ic0, R0 = 600000., 350000., 250000., 240000., 220000., 200000., 0.0
x0 = np.array([S0, V0, Ia0, As0, Is0, Ic0, R0], dtype=float)

# Time and fractional orders
t_max = 30.0
h = 0.1
t = np.arange(0.0, t_max + h, h)
M = len(t)
nu_list = [0.7, 0.8, 0.9, 1.0]

# Control strategies - with descriptions of which compartments each affects
# u1: Education - reduces effective contacts (affects transmission)
# u2: Prophylactic vaccination - protects susceptibles (affects S -> V)
# u3: Early screening - detects asymptomatic (affects Ia -> As)
# u4: Therapeutic vaccination - boosts immunity in infected (affects As, Is progression)
# u5: Cancer treatment - manages invasive cases (affects Ic mortality/recovery)
strategies = {
    "No Control": [],
    "u1 (Education)": [0],
    "u2 (Vaccination)": [1],
    "u3 (Screening)": [2],
    "u4 (Therapeutic)": [3],
    "u5 (Treatment)": [4],
    "u1+u2+u3": [0, 1, 2],
    "u1+u2+u3+u4": [0, 1, 2, 3],
    "u1+u2+u3+u4+u5": [0, 1, 2, 3, 4],
}

# Objective cost weights
A1, A2, A3, A4 = 1.0, 1.0, 1.0, 1.0
B1, B2, B3, B4, B5 = 0.5, 0.5, 0.5, 0.5, 0.5

# FBSM solver settings
MAX_FBSM_ITER = 40
TOL_FBSM = 1e-4
relax = 0.6

# Sensitivity analysis parameters
SENSITIVITY_DELTA = 0.01  # 1% perturbation for local sensitivity


# ------------------ ABM coefficient helpers ------------------
def B_nu(nu):
    return 1.0 - nu + nu / gamma(nu)


def A_coeff(k, n, nu):
    return ((n + 1 - k) ** nu * (n - k + 2 + nu) -
            (n - k) ** nu * (n - k + 2 + 2 * nu))


def B_coeff(k, n, nu):
    return ((n + 1 - k) ** (nu + 1) -
            (n - k) ** nu * (n - k + 1 + nu))


def precompute_AB(nu, M):
    A_store = [None] * (M - 1)
    B_store = [None] * (M - 1)
    for n in range(M - 1):
        A_store[n] = np.array([A_coeff(k, n, nu) for k in range(n + 1)], dtype=float)
        if n >= 1:
            B_store[n] = np.array([B_coeff(k, n, nu) for k in range(1, n + 1)], dtype=float)
        else:
            B_store[n] = np.array([], dtype=float)
    return A_store, B_store


# ------------------ Model RHS helpers ------------------
def lambda_u1(Ia, As_, Is_, Ic, u1):
    return (1.0 - u1) * beta * (Ia + kappa1 * As_ + kappa2 * Is_ + kappa3 * Ic) / N


def rhs_state_components(x_vec, u_vec):
    S, V, Ia, As_, Is_, Ic, R_ = x_vec
    u1, u2, u3, u4, u5 = u_vec
    lam = lambda_u1(Ia, As_, Is_, Ic, u1)
    fS = Pi - (lam + mu + omega * (1.0 + u2)) * S + rho * R_ + theta * V
    fV = omega * (1.0 + u2) * S - (theta + mu) * V
    fIa = lam * S - (mu + tau * alpha * (1.0 + u3)) * Ia
    fAs = tau * alpha * (1.0 + u3) * Ia - (mu + sigma * (1.0 + u4)) * As_
    fIs = (1.0 - tau) * alpha * Ia - (mu + phi + delta * (1.0 + u4)) * Is_
    fIc = phi * Is_ - (mu + gamma_param + varepsilon * (1.0 + u5)) * Ic
    fR = sigma * (1.0 + u4) * As_ + delta * (1.0 + u4) * Is_ + varepsilon * (1.0 + u5) * Ic - (mu + rho) * R_
    return np.array([fS, fV, fIa, fAs, fIs, fIc, fR])


# ------------------ ABM predictor/corrector ------------------
def abm_predictor_states(X_hist, U_hist, n, nu, A_store):
    Bnu = B_nu(nu)
    prefactor = (nu * (h ** nu)) / (Bnu * gamma(nu + 2))
    f_all = np.array([rhs_state_components(X_hist[k], U_hist[k]) for k in range(n + 1)])
    sumA = A_store[n] @ f_all
    rhs_n = rhs_state_components(X_hist[n], U_hist[n])
    const_factor = (1.0 - nu) / Bnu
    Xp = X_hist[0] + const_factor * rhs_n + prefactor * sumA
    return np.maximum(Xp, 0.0)


def abm_corrector_states(X_hist, U_hist, Xp, Up_next_pred, n, nu, A_store):
    Bnu = B_nu(nu)
    prefactor = (nu * (h ** nu)) / (Bnu * gamma(nu + 2))
    const_factor = (1.0 - nu) / Bnu
    f_all = np.array([rhs_state_components(X_hist[k], U_hist[k]) for k in range(n + 1)])
    f_pred = rhs_state_components(Xp, Up_next_pred)
    sumA = A_store[n] @ f_all
    X_new = X_hist[0] + const_factor * f_pred + prefactor * sumA + prefactor * f_pred
    return np.maximum(X_new, 0.0)


# ------------------ Costate RHS ------------------
def rhs_costate_components(x_vec, lam_vec, u_vec):
    S, V, Ia, As_, Is_, Ic, R_ = x_vec
    lam1, lam2, lam3, lam4, lam5, lam6, lam7 = lam_vec
    u1, u2, u3, u4, u5 = u_vec
    common = (Ia + kappa1 * As_ + kappa2 * Is_ + kappa3 * Ic)
    dl1 = (beta / N) * (lam1 - lam3) * (1.0 - u1) * common + omega * (lam1 - lam2) * (1.0 + u2) + lam1 * mu
    dl2 = theta * (lam2 - lam1) + lam2 * mu
    dl3 = (beta / N) * (1.0 - u1) * (lam1 - lam3) * S + tau * alpha * (1.0 + u3) * (lam3 - lam4) - alpha * (
            1.0 - tau) * lam5 + lam3 * mu - A1
    dl4 = kappa1 * (beta / N) * (1.0 - u1) * (lam1 - lam3) * S + (1.0 + u4) * (lam4 - lam7) + lam4 * mu - A2
    dl5 = kappa2 * (beta / N) * (1.0 - u1) * (lam1 - lam3) * S + delta * (1.0 + u4) * (lam5 - lam7) + phi * (
            lam5 - lam6) + lam5 * mu - A3
    dl6 = kappa3 * (beta / N) * (1.0 - u1) * (lam1 - lam3) * S + varepsilon * (1.0 + u5) * (lam6 - lam7) + (
            mu + gamma_param) * lam6 - A4
    dl7 = rho * (lam7 - lam1) + lam7 * mu
    return np.array([dl1, dl2, dl3, dl4, dl5, dl6, dl7])


# ------------------ Update controls ------------------
def update_controls_pointwise(X_traj, Lam_traj, active_indices):
    U = np.zeros((M, 5))
    for i in range(M):
        S, V, Ia, As_, Is_, Ic, R_ = X_traj[i]
        lam1, lam2, lam3, lam4, lam5, lam6, lam7 = Lam_traj[i]
        raw1 = (beta * S / (N * B1)) * (lam3 - lam1) * (Ia + kappa1 * As_ + kappa2 * Is_ + kappa3 * Ic)
        raw2 = (omega * S / B2) * (lam1 - lam2)
        raw3 = (tau * alpha / B3) * (lam3 - lam4) * Ia
        raw4 = (sigma / B4) * (lam4 - lam7) * As_ + (delta / B4) * (lam5 - lam7) * Is_
        raw5 = (varepsilon / B5) * (lam6 - lam7) * Ic
        raw = np.array([raw1, raw2, raw3, raw4, raw5])
        for j in range(5):
            if j in active_indices:
                U[i, j] = np.clip(raw[j], 0.0, 1.0)
    return U


# ------------------ Objective and Metrics ------------------
def compute_objective_J(X_traj, U_traj):
    Ia, As_, Is_, Ic = X_traj[:, 2], X_traj[:, 3], X_traj[:, 4], X_traj[:, 5]
    integrand = (A1 * Ia + A2 * As_ + A3 * Is_ + A4 * Ic +
                 0.5 * (B1 * U_traj[:, 0] ** 2 + B2 * U_traj[:, 1] ** 2 +
                        B3 * U_traj[:, 2] ** 2 + B4 * U_traj[:, 3] ** 2 + B5 * U_traj[:, 4] ** 2))
    return np.trapezoid(integrand, t)


def compute_epidemic_metrics(X_traj, t):
    """Compute key epidemic metrics from trajectory"""
    Ia, As_, Is_, Ic = X_traj[:, 2], X_traj[:, 3], X_traj[:, 4], X_traj[:, 5]
    total_infected = Ia + As_ + Is_ + Ic

    # Peak metrics
    peak_value = np.max(total_infected)
    peak_time = t[np.argmax(total_infected)]

    # Cumulative infections (area under total infected curve)
    cumulative = np.trapezoid(total_infected, t)

    # Final disease burden
    final_burden = total_infected[-1]

    return {
        'peak_value': peak_value,
        'peak_time': peak_time,
        'cumulative': cumulative,
        'final_burden': final_burden
    }


# ------------------ Main FBSM solver ------------------
def solve_strategy_abm_abc(active_indices, nu, max_iter=MAX_FBSM_ITER, tol=TOL_FBSM, relax=relax, verbose=True):
    start_time = time.time()
    A_store, _ = precompute_AB(nu, M)
    U = np.zeros((M, 5))
    X = np.zeros((M, 7))
    X[0] = x0.copy()

    for n in range(M - 1):
        Xp = abm_predictor_states(X[:n + 1], U[:n + 1], n, nu, A_store)
        X[n + 1] = abm_corrector_states(X[:n + 1], U[:n + 1], Xp, U[n], n, nu, A_store)

    for it in range(max_iter):
        Lam = np.zeros((M, 7))
        Lam[-1] = np.zeros(7)
        for idx in range(M - 2, -1, -1):
            g_local = rhs_costate_components(X[idx + 1], Lam[idx + 1], U[idx + 1])
            Lam[idx] = Lam[idx + 1] - (h ** nu) * g_local
        Lam = np.nan_to_num(Lam)

        U_new = update_controls_pointwise(X, Lam, active_indices)
        U = (1 - relax) * U + relax * U_new

        X_new = np.zeros_like(X)
        X_new[0] = x0.copy()
        for n in range(M - 1):
            Xp = abm_predictor_states(X_new[:n + 1], U[:n + 1], n, nu, A_store)
            X_new[n + 1] = abm_corrector_states(X_new[:n + 1], U[:n + 1], Xp, U[n], n, nu, A_store)

        diff = max(np.linalg.norm(X_new - X) / (np.linalg.norm(X) + 1e-12),
                   np.linalg.norm(U - U_new) / (np.linalg.norm(U_new) + 1e-12))
        X = X_new
        if verbose and it % 5 == 0:
            print(f"Iter {it + 1}: diff={diff:.3e}")
        if diff < tol:
            if verbose:
                print(f"Converged after {it + 1} iterations for ν={nu}")
            break

    Jval = compute_objective_J(X, U)
    metrics = compute_epidemic_metrics(X, t)

    if verbose:
        print(f"→ Strategy {active_indices}, ν={nu}, J={Jval:.4e}, time={time.time() - start_time:.1f}s")

    return {"X": X, "U": U, "Lam": Lam, "J": Jval, "metrics": metrics}


# ------------------ LOCAL SENSITIVITY ANALYSIS FUNCTIONS ------------------
def local_sensitivity_analysis(base_results, strategies_map, nu_list_local, control_indices=[1, 2]):
    """
    Perform local sensitivity analysis for specified controls (u2 and u3 by default)
    by perturbing control efficacy parameters and observing effect on objective J.

    Parameters:
    - base_results: Results from baseline simulation
    - strategies_map: Dictionary of strategies
    - nu_list_local: List of fractional orders
    - control_indices: Indices of controls to analyze (1=u2 vaccination, 2=u3 screening)

    Returns:
    - sensitivity_results: Dictionary with sensitivity metrics
    """
    print("\n" + "=" * 80)
    print("LOCAL SENSITIVITY ANALYSIS FOR u2 (VACCINATION) AND u3 (SCREENING)")
    print("=" * 80)

    # Define perturbation parameters for each control
    # For u2 (vaccination): affects omega multiplier (1+u2)
    # For u3 (screening): affects tau*alpha multiplier (1+u3)

    perturbation = SENSITIVITY_DELTA  # 1% perturbation
    sensitivity_results = {}

    # Analyze strategies that include both u2 and u3 for fair comparison
    target_strategies = ["u2 (Vaccination)", "u3 (Screening)", "u1+u2+u3", "u1+u2+u3+u4", "u1+u2+u3+u4+u5"]

    for nu in nu_list_local:
        sensitivity_results[nu] = {}

        for strategy_name in target_strategies:
            if strategy_name not in base_results:
                continue

            print(f"\nAnalyzing {strategy_name} at ν={nu}")

            # Get baseline result
            baseline = base_results[strategy_name][nu]
            J_base = baseline['J']
            active_idxs = strategies_map[strategy_name]

            # Initialize storage for sensitivity metrics
            sens_u2 = {}
            sens_u3 = {}

            # --- Sensitivity for u2 (vaccination) ---
            if 1 in active_idxs or strategy_name == "u2 (Vaccination)":
                print(f"  Perturbing u2 efficacy by ±{perturbation * 100:.1f}%...")

                # Positive perturbation (increase efficacy)
                # We simulate by artificially increasing u2 values in the control trajectory
                U_perturbed_pos = baseline['U'].copy()
                U_perturbed_pos[:, 1] = np.clip(U_perturbed_pos[:, 1] * (1 + perturbation), 0, 1)

                # Re-simulate states with perturbed controls
                A_store, _ = precompute_AB(nu, M)
                X_perturbed_pos = np.zeros_like(baseline['X'])
                X_perturbed_pos[0] = x0.copy()

                for n in range(M - 1):
                    Xp = abm_predictor_states(X_perturbed_pos[:n + 1], U_perturbed_pos[:n + 1], n, nu, A_store)
                    X_perturbed_pos[n + 1] = abm_corrector_states(X_perturbed_pos[:n + 1], U_perturbed_pos[:n + 1],
                                                                  Xp, U_perturbed_pos[n], n, nu, A_store)

                J_pos = compute_objective_J(X_perturbed_pos, U_perturbed_pos)

                # Negative perturbation (decrease efficacy)
                U_perturbed_neg = baseline['U'].copy()
                U_perturbed_neg[:, 1] = np.clip(U_perturbed_neg[:, 1] * (1 - perturbation), 0, 1)

                X_perturbed_neg = np.zeros_like(baseline['X'])
                X_perturbed_neg[0] = x0.copy()

                for n in range(M - 1):
                    Xp = abm_predictor_states(X_perturbed_neg[:n + 1], U_perturbed_neg[:n + 1], n, nu, A_store)
                    X_perturbed_neg[n + 1] = abm_corrector_states(X_perturbed_neg[:n + 1], U_perturbed_neg[:n + 1],
                                                                  Xp, U_perturbed_neg[n], n, nu, A_store)

                J_neg = compute_objective_J(X_perturbed_neg, U_perturbed_neg)

                # Calculate sensitivity metrics
                sens_u2 = {
                    'J_base': J_base,
                    'J_pos': J_pos,
                    'J_neg': J_neg,
                    'delta_J_pos': (J_pos - J_base) / J_base * 100,  # percent change
                    'delta_J_neg': (J_neg - J_base) / J_base * 100,
                    'sensitivity_coeff': ((J_pos - J_neg) / (2 * perturbation * J_base))  # normalized sensitivity
                }

                print(f"    u2 +{perturbation * 100:.1f}%: J Δ = {sens_u2['delta_J_pos']:+.2f}%")
                print(f"    u2 -{perturbation * 100:.1f}%: J Δ = {sens_u2['delta_J_neg']:+.2f}%")
                print(f"    Sensitivity coefficient: {sens_u2['sensitivity_coeff']:.3f}")

            # --- Sensitivity for u3 (screening) ---
            if 2 in active_idxs or strategy_name == "u3 (Screening)":
                print(f"  Perturbing u3 efficacy by ±{perturbation * 100:.1f}%...")

                # Positive perturbation
                U_perturbed_pos = baseline['U'].copy()
                U_perturbed_pos[:, 2] = np.clip(U_perturbed_pos[:, 2] * (1 + perturbation), 0, 1)

                A_store, _ = precompute_AB(nu, M)
                X_perturbed_pos = np.zeros_like(baseline['X'])
                X_perturbed_pos[0] = x0.copy()

                for n in range(M - 1):
                    Xp = abm_predictor_states(X_perturbed_pos[:n + 1], U_perturbed_pos[:n + 1], n, nu, A_store)
                    X_perturbed_pos[n + 1] = abm_corrector_states(X_perturbed_pos[:n + 1], U_perturbed_pos[:n + 1],
                                                                  Xp, U_perturbed_pos[n], n, nu, A_store)

                J_pos = compute_objective_J(X_perturbed_pos, U_perturbed_pos)

                # Negative perturbation
                U_perturbed_neg = baseline['U'].copy()
                U_perturbed_neg[:, 2] = np.clip(U_perturbed_neg[:, 2] * (1 - perturbation), 0, 1)

                X_perturbed_neg = np.zeros_like(baseline['X'])
                X_perturbed_neg[0] = x0.copy()

                for n in range(M - 1):
                    Xp = abm_predictor_states(X_perturbed_neg[:n + 1], U_perturbed_neg[:n + 1], n, nu, A_store)
                    X_perturbed_neg[n + 1] = abm_corrector_states(X_perturbed_neg[:n + 1], U_perturbed_neg[:n + 1],
                                                                  Xp, U_perturbed_neg[n], n, nu, A_store)

                J_neg = compute_objective_J(X_perturbed_neg, U_perturbed_neg)

                # Calculate sensitivity metrics
                sens_u3 = {
                    'J_base': J_base,
                    'J_pos': J_pos,
                    'J_neg': J_neg,
                    'delta_J_pos': (J_pos - J_base) / J_base * 100,
                    'delta_J_neg': (J_neg - J_base) / J_base * 100,
                    'sensitivity_coeff': ((J_pos - J_neg) / (2 * perturbation * J_base))
                }

                print(f"    u3 +{perturbation * 100:.1f}%: J Δ = {sens_u3['delta_J_pos']:+.2f}%")
                print(f"    u3 -{perturbation * 100:.1f}%: J Δ = {sens_u3['delta_J_neg']:+.2f}%")
                print(f"    Sensitivity coefficient: {sens_u3['sensitivity_coeff']:.3f}")

            sensitivity_results[nu][strategy_name] = {
                'u2': sens_u2 if sens_u2 else None,
                'u3': sens_u3 if sens_u3 else None
            }

    return sensitivity_results


def plot_sensitivity_heatmap(sensitivity_results, nu_list_local, save_figs=False):
    """Create heatmap visualization of sensitivity coefficients"""

    # Extract strategies
    strategies_list = list(sensitivity_results[nu_list_local[0]].keys())

    # Create matrices for u2 and u3 sensitivity
    sens_matrix_u2 = np.zeros((len(strategies_list), len(nu_list_local)))
    sens_matrix_u3 = np.zeros((len(strategies_list), len(nu_list_local)))

    for i, strategy in enumerate(strategies_list):
        for j, nu in enumerate(nu_list_local):
            if strategy in sensitivity_results[nu]:
                u2_data = sensitivity_results[nu][strategy].get('u2')
                u3_data = sensitivity_results[nu][strategy].get('u3')

                if u2_data:
                    sens_matrix_u2[i, j] = u2_data['sensitivity_coeff']
                if u3_data:
                    sens_matrix_u3[i, j] = u3_data['sensitivity_coeff']

    # Create heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # u2 heatmap
    im1 = axes[0].imshow(sens_matrix_u2, cmap='RdBu_r', aspect='auto',
                         vmin=-max(abs(sens_matrix_u2.min()), abs(sens_matrix_u2.max())),
                         vmax=max(abs(sens_matrix_u2.min()), abs(sens_matrix_u2.max())))
    axes[0].set_xticks(range(len(nu_list_local)))
    axes[0].set_xticklabels([f'ν={nu}' for nu in nu_list_local])
    axes[0].set_yticks(range(len(strategies_list)))
    axes[0].set_yticklabels(strategies_list)
    axes[0].set_title('Sensitivity to u2 (Vaccination) Efficacy')
    axes[0].set_xlabel('Fractional Order')
    plt.colorbar(im1, ax=axes[0], label='Sensitivity Coefficient')

    # Add text annotations
    for i in range(len(strategies_list)):
        for j in range(len(nu_list_local)):
            if sens_matrix_u2[i, j] != 0:
                text = axes[0].text(j, i, f'{sens_matrix_u2[i, j]:.3f}',
                                    ha="center", va="center",
                                    color="white" if abs(sens_matrix_u2[i, j]) > 0.5 else "black")

    # u3 heatmap
    im2 = axes[1].imshow(sens_matrix_u3, cmap='RdBu_r', aspect='auto',
                         vmin=-max(abs(sens_matrix_u3.min()), abs(sens_matrix_u3.max())),
                         vmax=max(abs(sens_matrix_u3.min()), abs(sens_matrix_u3.max())))
    axes[1].set_xticks(range(len(nu_list_local)))
    axes[1].set_xticklabels([f'ν={nu}' for nu in nu_list_local])
    axes[1].set_yticks(range(len(strategies_list)))
    axes[1].set_yticklabels(strategies_list)
    axes[1].set_title('Sensitivity to u3 (Screening) Efficacy')
    axes[1].set_xlabel('Fractional Order')
    plt.colorbar(im2, ax=axes[1], label='Sensitivity Coefficient')

    # Add text annotations
    for i in range(len(strategies_list)):
        for j in range(len(nu_list_local)):
            if sens_matrix_u3[i, j] != 0:
                text = axes[1].text(j, i, f'{sens_matrix_u3[i, j]:.3f}',
                                    ha="center", va="center",
                                    color="white" if abs(sens_matrix_u3[i, j]) > 0.5 else "black")

    plt.tight_layout()

    if save_figs:
        plt.savefig('sensitivity_heatmap.pdf', dpi=300, bbox_inches='tight')
        print("Saved sensitivity_heatmap.pdf")

    plt.show()


def plot_sensitivity_bar_comparison(sensitivity_results, nu_list_local, save_figs=False):
    """Create bar chart comparing sensitivity coefficients across strategies"""

    # Use a single fractional order for clarity (e.g., ν=1.0)
    nu_ref = 1.0

    if nu_ref not in sensitivity_results:
        nu_ref = nu_list_local[-1]  # Use the last one if 1.0 not available

    strategies_list = list(sensitivity_results[nu_ref].keys())

    # Extract sensitivity coefficients
    u2_sens = []
    u3_sens = []
    strategy_labels = []

    for strategy in strategies_list:
        u2_data = sensitivity_results[nu_ref][strategy].get('u2')
        u3_data = sensitivity_results[nu_ref][strategy].get('u3')

        if u2_data:
            u2_sens.append(u2_data['sensitivity_coeff'])
        else:
            u2_sens.append(0)

        if u3_data:
            u3_sens.append(u3_data['sensitivity_coeff'])
        else:
            u3_sens.append(0)

        # Clean up label for display
        label = strategy.replace('u1+u2+u3+u4+u5', 'All Controls')
        label = label.replace('u1+u2+u3+u4', 'u1-u4')
        label = label.replace('u1+u2+u3', 'u1-u3')
        strategy_labels.append(label)

    # Create bar chart
    x = np.arange(len(strategies_list))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7))

    bars1 = ax.bar(x - width / 2, u2_sens, width, label='u2 (Vaccination)', color='skyblue', edgecolor='black')
    bars2 = ax.bar(x + width / 2, u3_sens, width, label='u3 (Screening)', color='lightcoral', edgecolor='black')

    ax.set_xlabel('Control Strategy', fontsize=12)
    ax.set_ylabel('Sensitivity Coefficient', fontsize=12)
    ax.set_title(f'Local Sensitivity Analysis (ν={nu_ref})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(strategy_labels, rotation=45, ha='right')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if abs(height) > 0.01:
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3 if height > 0 else -15),
                            textcoords="offset points",
                            ha='center', va='bottom' if height > 0 else 'top',
                            fontsize=9)

    plt.tight_layout()

    if save_figs:
        plt.savefig('sensitivity_bar_comparison.pdf', dpi=300, bbox_inches='tight')
        print("Saved sensitivity_bar_comparison.pdf")

    plt.show()


def generate_sensitivity_latex_table(sensitivity_results, nu_list_local, filename="sensitivity_analysis.tex"):
    """Generate LaTeX table for sensitivity analysis results"""

    with open(filename, 'w') as f:
        f.write("% LaTeX table for Local Sensitivity Analysis\n")
        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write(
            "\\caption{Local sensitivity analysis: Effect of $\\pm 1\\%$ perturbation in control efficacy on objective functional $J$. Sensitivity coefficient $S = \\frac{\\Delta J / J}{\\Delta p / p}$ measures relative change in objective per relative change in control efficacy.}\n")
        f.write("\\label{tab:sensitivity_analysis}\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\hline\n")
        f.write(
            "\\multirow{2}{*}{Strategy} & \\multirow{2}{*}{$\\nu$} & \\multicolumn{2}{c}{$u_2$ (Vaccination)} & \\multicolumn{2}{c}{$u_3$ (Screening)} \\\\\n")
        f.write("\\cline{3-6}\n")
        f.write("& & $\\Delta J_{+1\\%}$ (\\%) & Sensitivity & $\\Delta J_{+1\\%}$ (\\%) & Sensitivity \\\\\n")
        f.write("\\hline\n")

        for nu in nu_list_local:
            for strategy in sensitivity_results[nu].keys():
                # Clean strategy name for LaTeX
                latex_strategy = strategy.replace('_', '\\_')
                latex_strategy = latex_strategy.replace('+', '+')

                u2_data = sensitivity_results[nu][strategy].get('u2')
                u3_data = sensitivity_results[nu][strategy].get('u3')

                u2_delta = f"{u2_data['delta_J_pos']:+.2f}\\%" if u2_data else "---"
                u2_sens = f"{u2_data['sensitivity_coeff']:.3f}" if u2_data else "---"
                u3_delta = f"{u3_data['delta_J_pos']:+.2f}\\%" if u3_data else "---"
                u3_sens = f"{u3_data['sensitivity_coeff']:.3f}" if u3_data else "---"

                f.write(f"{latex_strategy} & {nu} & {u2_delta} & {u2_sens} & {u3_delta} & {u3_sens} \\\\\n")

            if nu != nu_list_local[-1]:
                f.write("\\cline{2-6}\n")

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print(f"Sensitivity LaTeX table saved to {filename}")


# ------------------ Run all strategies ------------------
def run_all(strategies_map, nu_list_local):
    results = {}
    for sname, idxs in strategies_map.items():
        print(f"\n{'=' * 60}")
        print(f"Running strategy: {sname}")
        print(f"{'=' * 60}")
        results[sname] = {}
        for nu in nu_list_local:
            print(f"\n  ν = {nu} ...")
            res = solve_strategy_abm_abc(idxs, nu, verbose=True)
            results[sname][nu] = res
    return results


# ------------------ Analysis and Reporting ------------------
def generate_summary_table(results, nu_list, baseline_strategy="No Control"):
    """Generate comprehensive summary table with relative reductions"""

    summary = {}

    for sname in results.keys():
        summary[sname] = {}
        for nu in nu_list:
            J = results[sname][nu]['J']
            metrics = results[sname][nu]['metrics']

            summary[sname][nu] = {
                'J': J,
                'peak_value': metrics['peak_value'],
                'peak_time': metrics['peak_time'],
                'cumulative': metrics['cumulative'],
                'final_burden': metrics['final_burden']
            }

    # Calculate relative reductions from baseline
    baseline_J = summary[baseline_strategy][nu_list[0]]['J']
    baseline_peak = summary[baseline_strategy][nu_list[0]]['peak_value']
    baseline_cum = summary[baseline_strategy][nu_list[0]]['cumulative']

    print("\n" + "=" * 100)
    print("EPIDEMIOLOGICAL SUMMARY - HPV CONTROL STRATEGIES")
    print("=" * 100)
    print(f"\nBaseline (No Control) at ν={nu_list[0]}:")
    print(f"  Objective J: {baseline_J:.4e}")
    print(f"  Peak infections: {baseline_peak:.0f}")
    print(f"  Cumulative infections: {baseline_cum:.0f}")
    print(f"  Final burden: {summary[baseline_strategy][nu_list[0]]['final_burden']:.0f}")

    print("\n" + "-" * 100)
    print(
        f"{'Strategy':<25} {'ν':<5} {'J Reduction':<15} {'Peak Reduction':<15} {'Cumulative Red.':<15} {'Peak Time':<10}")
    print("-" * 100)

    for sname in results.keys():
        if sname == baseline_strategy:
            continue
        for nu in nu_list:
            J_rel = (1 - summary[sname][nu]['J'] / baseline_J) * 100
            peak_rel = (1 - summary[sname][nu]['peak_value'] / baseline_peak) * 100
            cum_rel = (1 - summary[sname][nu]['cumulative'] / baseline_cum) * 100
            peak_time = summary[sname][nu]['peak_time']

            print(f"{sname:<25} {nu:<5} {J_rel:>12.1f}%   {peak_rel:>12.1f}%   {cum_rel:>12.1f}%   {peak_time:>6.1f}")

    print("=" * 100)

    return summary


def export_latex_tables(summary, nu_list, filename="hpv_control_summary.tex"):
    """Export comprehensive LaTeX tables"""

    with open(filename, 'w') as f:
        f.write("% LaTeX tables for HPV Control Strategy Analysis\n\n")

        # Table 1: Control function descriptions
        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write("\\caption{Description of control functions and their primary mechanisms.}\n")
        f.write("\\label{tab:control_descriptions}\n")
        f.write("\\begin{tabular}{lll}\n")
        f.write("\\hline\n")
        f.write("Control & Description & Primary Effect \\\\\n")
        f.write("\\hline\n")
        f.write("$u_1$ & Public health education & Reduces effective contact rate $\\beta$ \\\\\n")
        f.write("$u_2$ & Prophylactic vaccination & Increases movement $S \\rightarrow V$ \\\\\n")
        f.write("$u_3$ & Early screening & Increases detection $Ia \\rightarrow As$ \\\\\n")
        f.write("$u_4$ & Therapeutic vaccination & Accelerates clearance $As, Is \\rightarrow R$ \\\\\n")
        f.write("$u_5$ & Cancer treatment & Reduces cancer mortality $Ic \\rightarrow R$ \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n\n")

        # Table 2: Objective function values
        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write("\\caption{Objective functional values $J$ for each control strategy and fractional order.}\n")
        f.write("\\label{tab:objective_values}\n")
        f.write("\\begin{tabular}{l" + "c" * len(nu_list) + "}\n")
        f.write("\\hline\n")
        f.write("Strategy & " + " & ".join([f"$\\nu={nu}$" for nu in nu_list]) + " \\\\\n")
        f.write("\\hline\n")

        for sname in summary.keys():
            row = [sname] + [f"{summary[sname][nu]['J']:.4e}" for nu in nu_list]
            f.write(" & ".join(row) + " \\\\\n")

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n\n")

        # Table 3: Relative reductions
        baseline_J = summary["No Control"][nu_list[0]]['J']

        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write("\\caption{Relative reduction in objective function (\\%) compared to no-control baseline.}\n")
        f.write("\\label{tab:relative_reductions}\n")
        f.write("\\begin{tabular}{l" + "c" * len(nu_list) + "}\n")
        f.write("\\hline\n")
        f.write("Strategy & " + " & ".join([f"$\\nu={nu}$" for nu in nu_list]) + " \\\\\n")
        f.write("\\hline\n")

        for sname in summary.keys():
            if sname == "No Control":
                continue
            row = [sname] + [f"{(1 - summary[sname][nu]['J'] / baseline_J) * 100:.1f}\\%" for nu in nu_list]
            f.write(" & ".join(row) + " \\\\\n")

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n\n")

        # Table 4: Peak infection reduction
        baseline_peak = summary["No Control"][nu_list[0]]['peak_value']

        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write("\\caption{Peak infection reduction (\\%) compared to no-control baseline.}\n")
        f.write("\\label{tab:peak_reductions}\n")
        f.write("\\begin{tabular}{l" + "c" * len(nu_list) + "}\n")
        f.write("\\hline\n")
        f.write("Strategy & " + " & ".join([f"$\\nu={nu}$" for nu in nu_list]) + " \\\\\n")
        f.write("\\hline\n")

        for sname in summary.keys():
            if sname == "No Control":
                continue
            row = [sname] + [f"{(1 - summary[sname][nu]['peak_value'] / baseline_peak) * 100:.1f}\\%" for nu in nu_list]
            f.write(" & ".join(row) + " \\\\\n")

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n\n")

        print(f"LaTeX tables saved to {filename}")


# ------------------ Plot trajectories ------------------
def plot_strategy_grid(res_dict, strategies_map, nu_list_local, save_figs=False, out_prefix='fig'):
    comps = ['S(t)', 'V(t)', 'Ia(t)', 'As(t)', 'Is(t)', 'Ic(t)', 'R(t)']
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    plt.rcParams['axes.formatter.useoffset'] = True
    plt.rcParams['axes.formatter.limits'] = (-3, 3)

    for sname in strategies_map.keys():
        fig, axes = plt.subplots(3, 3, figsize=(14, 10))
        for j, comp in enumerate(comps):
            ax = axes[j // 3, j % 3]
            for i, nu in enumerate(nu_list_local):
                X = res_dict[sname][nu]['X']
                ax.plot(t, X[:, j], label=f"ν={nu}", color=colors[i], linewidth=2.5)
            ax.set_xlim(0, t_max)
            ymax = max([res_dict[sname][nu]['X'][:, j].max() for nu in nu_list_local])
            ax.set_ylim(0, max(1.0, ymax * 1.05))
            ax.set_xlabel("Time (years)")
            ax.set_ylabel(comp)
            ax.grid(True, alpha=0.3)
            ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
            if ax.yaxis.get_offset_text() is not None:
                ax.yaxis.get_offset_text().set_fontsize(9)
            fmt = mticker.ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-3, 3))
            ax.yaxis.set_major_formatter(fmt)
            ax.legend(loc="best", fontsize=8)

        for j in range(len(comps), 9):
            axes[j // 3, j % 3].axis("off")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        if save_figs:
            fname = f"{out_prefix}_{sname.replace('+', '_').replace(' ', '_')}.pdf"
            plt.savefig(fname, dpi=300, bbox_inches='tight')
            print(f"Saved {fname}")
        plt.show()


# ------------------ Barograph Plots ------------------
def plot_bar_comparison_objective(results, nu_list):
    """Bar chart comparing objective values across control strategies."""
    strategies_list = list(results.keys())
    n_strategies = len(strategies_list)
    n_orders = len(nu_list)

    J_matrix = np.zeros((n_strategies, n_orders))
    for i, strat in enumerate(strategies_list):
        for j, nu in enumerate(nu_list):
            J_matrix[i, j] = results[strat][nu]['J']

    x = np.arange(n_strategies)
    width = 0.8 / max(1, n_orders)
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_orders))

    for j, nu in enumerate(nu_list):
        ax.bar(x + (j - (n_orders - 1) / 2) * width, J_matrix[:, j],
               width, label=f"ν={nu}", color=colors[j], edgecolor='black', linewidth=0.8)

    ax.set_xlabel("Control Strategy", fontsize=12)
    ax.set_ylabel("Objective Functional Value (J)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies_list, rotation=45, ha='right')
    ax.legend(title="Fractional Order", fontsize=9)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_bar_final_disease_burden(results, nu_list):
    """Bar chart comparing final disease burden."""
    strategies_list = list(results.keys())
    n_strategies = len(strategies_list)
    n_orders = len(nu_list)

    burden_matrix = np.zeros((n_strategies, n_orders))
    for i, strat in enumerate(strategies_list):
        for j, nu in enumerate(nu_list):
            X = results[strat][nu]['X']
            Ia, As_, Is_, Ic = X[:, 2], X[:, 3], X[:, 4], X[:, 5]
            burden_matrix[i, j] = Ia[-1] + As_[-1] + Is_[-1] + Ic[-1]

    x = np.arange(n_strategies)
    width = 0.8 / max(1, n_orders)
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, n_orders))

    for j, nu in enumerate(nu_list):
        ax.bar(x + (j - (n_orders - 1) / 2) * width, burden_matrix[:, j],
               width, label=f"ν={nu}", color=colors[j], edgecolor='black', linewidth=0.8)

    ax.set_xlabel("Control Strategy", fontsize=12)
    ax.set_ylabel("Final Disease Burden (Ia + As + Is + Ic)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies_list, rotation=45, ha='right')
    ax.legend(title="Fractional Order", fontsize=9)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


# ------------------ MAIN ------------------
# ... (previous code remains the same until the MAIN section)

# ------------------ MAIN ------------------
if __name__ == "__main__":
    # Run simulation for all strategies and fractional orders
    results = run_all(strategies, nu_list)

    # Generate summary tables
    summary = generate_summary_table(results, nu_list)

    # Export LaTeX tables
    export_latex_tables(summary, nu_list)

    # Perform local sensitivity analysis for u2 and u3
    sensitivity_results = local_sensitivity_analysis(results, strategies, nu_list, control_indices=[1, 2])

    # Plot sensitivity visualizations
    plot_sensitivity_heatmap(sensitivity_results, nu_list, save_figs=True)
    plot_sensitivity_bar_comparison(sensitivity_results, nu_list, save_figs=True)

    # Generate sensitivity LaTeX table
    generate_sensitivity_latex_table(sensitivity_results, nu_list, filename="sensitivity_analysis.tex")

    # Plot time-series grids for key strategies
    key_strategies = ["No Control", "u1+u2+u3", "u1+u2+u3+u4", "u1+u2+u3+u4+u5"]
    key_strat_dict = {k: strategies[k] for k in key_strategies if k in strategies}
    plot_strategy_grid(results, key_strat_dict, nu_list, save_figs=True, out_prefix='fig_trajectories')

    # Plot barographs
    plot_bar_comparison_objective(results, nu_list)
    plt.savefig('fig_objective_comparison.pdf', dpi=300, bbox_inches='tight')

    plot_bar_final_disease_burden(results, nu_list)
    plt.savefig('fig_disease_burden.pdf', dpi=300, bbox_inches='tight')

    print("\nAll simulations and sensitivity analysis complete.")
    print("\nGenerated figures:")
    print("  - fig_trajectories_*.pdf (time series for key strategies)")
    print("  - fig_objective_comparison.pdf (bar chart of objective values)")
    print("  - fig_disease_burden.pdf (bar chart of final disease burden)")
    print("  - sensitivity_heatmap.pdf (heatmap of sensitivity coefficients)")
    print("  - sensitivity_bar_comparison.pdf (bar chart comparing sensitivities)")
    print("\nGenerated LaTeX tables:")
    print("  - hpv_control_summary.tex (main results)")
    print("  - sensitivity_analysis.tex (sensitivity analysis results)")