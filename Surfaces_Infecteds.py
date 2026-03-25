# ============================================================
# rectified_surface_plots_hpv.py
# Build 3D surfaces for infected classes (Ia, As, Is, Ic)
# for "No Control" and "With Controls" at nu = 0.7,0.8,0.9,1.0
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from math import gamma
import time
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection
import matplotlib.ticker as ticker

# ------------------ (keep your model parameters) ------------------
N = 1_860_000.0
mu = 0.1
gamma_param = 0.005
theta = 0.1
beta = 0.556
kappa1, kappa2, kappa3 = 0.16, 0.81, 0.72
alpha, sigma, delta, phi, tau, varepsilon = 0.5, 0.981, 0.099, 0.57, 0.9, 0.0099
Pi, omega, rho = 186_000.0, 0.85, 0.25
S0, V0, Ia0, As0, Is0, Ic0, R0 = 600000., 350000., 250000., 240000., 220000., 200000., 0.0
x0 = np.array([S0, V0, Ia0, As0, Is0, Ic0, R0], dtype=float)

t_max = 30.0
h = 0.1
t = np.arange(0.0, t_max + h, h)
M = len(t)
nu_list = [0.7, 0.8, 0.9, 1.0]

# Use only two "grids" (cases) requested by the user:
strategies = {
    "No Control": [],  # no active indices => all u=0
    "With Controls (all u)": [0, 1, 2, 3, 4],  # representative full-control case
}

# objective weights (kept)
A1, A2, A3, A4 = 1.0, 1.0, 1.0, 1.0
B1, B2, B3, B4, B5 = 0.5, 0.5, 0.5, 0.5, 0.5

# FBSM settings
MAX_FBSM_ITER = 40
TOL_FBSM = 1e-4
relax = 0.6


# ------------------ ABM coefficient helpers ------------------
def B_nu(nu):
    return 1.0 - nu + nu / gamma(nu)


def A_coeff(k, n, nu):
    return ((n + 1 - k) ** nu * (n - k + 2 + nu) - (n - k) ** nu * (n - k + 2 + 2 * nu))


def B_coeff(k, n, nu):
    return ((n + 1 - k) ** (nu + 1) - (n - k) ** nu * (n - k + 1 + nu))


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
    sumA = A_store[n] @ f_all  # weighted sum of vectors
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


# ------------------ Objective ------------------
def compute_objective_J(X_traj, U_traj):
    Ia, As_, Is_, Ic = X_traj[:, 2], X_traj[:, 3], X_traj[:, 4], X_traj[:, 5]
    integrand = (A1 * Ia + A2 * As_ + A3 * Is_ + A4 * Ic + 0.5 * (
            B1 * U_traj[:, 0] ** 2 + B2 * U_traj[:, 1] ** 2 + B3 * U_traj[:, 2] ** 2 + B4 * U_traj[:, 3] ** 2 + B5 *
            U_traj[:, 4] ** 2))
    return np.trapezoid(integrand, t)


# ------------------ Main FBSM solver ------------------
def solve_strategy_abm_abc(active_indices, nu, max_iter=MAX_FBSM_ITER, tol=TOL_FBSM, relax=relax, verbose=False):
    start_time = time.time()
    A_store, _ = precompute_AB(nu, M)

    # Initialize controls and state arrays
    U = np.zeros((M, 5))
    X = np.zeros((M, 7))
    X[0] = x0.copy()

    # Initial forward pass (no costates yet)
    for n in range(M - 1):
        Xp = abm_predictor_states(X[:n + 1], U[:n + 1], n, nu, A_store)
        X[n + 1] = abm_corrector_states(X[:n + 1], U[:n + 1], Xp, U[n], n, nu, A_store)

    # If no controls active, skip FBSM iterations (U remains zero) to save time
    if len(active_indices) == 0:
        Jval = compute_objective_J(X, U)
        if verbose:
            print(f"(No Control) ν={nu}, J={Jval:.4e}, time={time.time() - start_time:.1f}s")
        return {"X": X, "U": U, "Lam": np.zeros_like(X), "J": Jval}

    # Full FBSM loop for active control case
    for it in range(max_iter):
        Lam = np.zeros((M, 7))
        Lam[-1] = np.zeros(7)

        # backward integration (simple Euler-like step consistent with your code structure)
        for idx in range(M - 2, -1, -1):
            g_local = rhs_costate_components(X[idx + 1], Lam[idx + 1], U[idx + 1])
            Lam[idx] = Lam[idx + 1] - (h ** nu) * g_local
        Lam = np.nan_to_num(Lam)

        U_new = update_controls_pointwise(X, Lam, active_indices)
        U = (1 - relax) * U + relax * U_new

        # forward integration with new controls
        X_new = np.zeros_like(X)
        X_new[0] = x0.copy()
        for n in range(M - 1):
            Xp = abm_predictor_states(X_new[:n + 1], U[:n + 1], n, nu, A_store)
            X_new[n + 1] = abm_corrector_states(X_new[:n + 1], U[:n + 1], Xp, U[n], n, nu, A_store)

        diff = max(np.linalg.norm(X_new - X) / (np.linalg.norm(X) + 1e-12),
                   np.linalg.norm(U - U_new) / (np.linalg.norm(U_new) + 1e-12))
        X = X_new

        if verbose:
            print(f"Iter {it + 1}: diff={diff:.3e}")
        if diff < tol:
            if verbose:
                print(f"Converged after {it + 1} iterations for ν={nu}")
            break

    Jval = compute_objective_J(X, U)
    if verbose:
        print(f"→ Strategy {active_indices}, ν={nu}, J={Jval:.4e}, time={time.time() - start_time:.1f}s")
    return {"X": X, "U": U, "Lam": Lam, "J": Jval}


# ------------------ Run selected two strategies and collect surfaces ------------------
def collect_surfaces_for_strategies(strategies_map, nu_values, verbose=False):
    """Run solver for each strategy and nu, return dict[strat] -> dict with infected matrices (len(nu) x M)."""
    results = {}
    for sname, idxs in strategies_map.items():
        if verbose:
            print(f"\nRunning strategy: {sname}")
        infected_stack = np.zeros((len(nu_values), M, 4))  # nu x time x infected_components
        meta = {}
        for i, nu in enumerate(nu_values):
            if verbose:
                print(f"  ν = {nu} ...")
            res = solve_strategy_abm_abc(idxs, nu, verbose=verbose)
            X = res['X']
            # infected order: Ia (index 2), As (3), Is (4), Ic (5)
            infected_stack[i, :, 0] = X[:, 2]
            infected_stack[i, :, 1] = X[:, 3]
            infected_stack[i, :, 2] = X[:, 4]
            infected_stack[i, :, 3] = X[:, 5]
            meta[nu] = {"J": res["J"]}
        results[sname] = {"infected": infected_stack, "meta": meta}
    return results


# ------------------ Surface plotting ------------------
def plot_infected_surfaces(results, nu_values):
    # Define axis labels for each infected class
    z_labels = [r'$I_a(t)$', r'$A_s(t)$', r'$I_s(t)$', r'$I_c(t)$']

    # Create separate figures for each strategy
    for sname in results.keys():
        # Use a more compact figure size that fits on a standard page
        fig = plt.figure(figsize=(16, 12))  # Reduced from (18, 14)
        #fig.suptitle(f'Infected Classes - {sname}', fontsize=16, fontweight='bold', y=0.98)  # Reduced fontsize

        infected_stack = results[sname]["infected"]  # shape (len(nu), M, 4)
        Nu_mesh, T_mesh = np.meshgrid(nu_values, t, indexing='ij')  # shapes: (len(nu), M)

        # Define vibrant colormaps for each surface
        colormaps = ['plasma', 'viridis', 'inferno', 'magma']

        # Create 2x2 grid of subplots for the four infected classes
        for j in range(4):
            ax = fig.add_subplot(2, 2, j + 1, projection='3d')
            Z = infected_stack[:, :, j]  # shape (len(nu), M)

            # Calculate proper min and max for uniform color distribution
            vmin = np.min(Z)
            vmax = np.max(Z)
            if vmax - vmin < 1e-10:  # Handle constant data
                vmax = vmin + 1e-10

            # Create beautiful surface with thoroughly uniform color distribution
            surf = ax.plot_surface(T_mesh, Nu_mesh, Z,
                                   cmap=colormaps[j],
                                   linewidth=0.01,  # Thinner lines for compact display
                                   antialiased=True,
                                   alpha=1.0,
                                   edgecolor='white',
                                   rstride=1,
                                   cstride=1,
                                   shade=True,
                                   vmin=vmin,
                                   vmax=vmax)

            # Set axis labels with proper formatting and reduced padding
            ax.set_xlabel("Time (years)", fontsize=10, labelpad=8)  # Reduced fontsize and padding
            ax.set_ylabel("Fractional order ν", fontsize=10, labelpad=8)

            # Determine the appropriate exponent for scientific notation
            max_val = np.max(np.abs(Z))
            if max_val > 0:
                exponent = int(np.floor(np.log10(max_val)))
            else:
                exponent = 0

            # Set z-axis label with 10^p notation
            ax.set_zlabel(z_labels[j] + f' ($\\times 10^{{{exponent}}}$)',
                          fontsize=11, labelpad=12, rotation=90)  # Reduced fontsize and padding

            # Create custom formatter that shows coefficients
            class ScientificFormatter(ticker.ScalarFormatter):
                def __init__(self, exponent, **kwargs):
                    super().__init__(**kwargs)
                    self.exponent = exponent

                def __call__(self, x, pos=None):
                    if x == 0:
                        return "0"
                    # Convert to coefficient
                    coeff = x / (10 ** self.exponent)
                    # Show coefficient for all ticks
                    return f"{coeff:.1f}"

            # Apply custom formatter to z-axis
            formatter = ScientificFormatter(exponent)
            ax.zaxis.set_major_formatter(formatter)

            # Set z-axis limits and ticks
            z_min, z_max = np.min(Z), np.max(Z)
            ax.set_zlim(z_min, z_max)

            # Create appropriate number of ticks (reduced for compactness)
            n_ticks = 5  # Reduced from 6
            z_ticks = np.linspace(z_min, z_max, n_ticks)
            ax.set_zticks(z_ticks)

            # Improve tick formatting with smaller fonts
            ax.tick_params(axis='both', which='major', labelsize=9)  # Reduced from 11
            ax.tick_params(axis='z', which='major', labelsize=8, pad=5)  # Reduced from 10,8

            # Set optimized viewing angle to reduce overlap
            ax.view_init(elev=20, azim=-120)  # Adjusted for better fit

            # Add colorbar with optimized positioning to avoid overlap
            # Position colorbars on the right side with proper spacing
            cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=15, pad=0.08)  # Reduced shrink, increased pad

            # Set colorbar label with proper positioning
            cbar.set_label(z_labels[j] + f' ($\\times 10^{{{exponent}}}$)',
                           fontsize=10, rotation=90, labelpad=15)  # Vertical label

            # Format colorbar ticks as coefficients
            cbar_ticks = np.linspace(vmin, vmax, n_ticks)
            cbar.set_ticks(cbar_ticks)
            cbar.set_ticklabels([f'{(tick / (10 ** exponent)):.1f}' for tick in cbar_ticks])
            cbar.ax.tick_params(labelsize=8)  # Smaller colorbar tick labels

            # Set background color and grid for better contrast
            ax.xaxis.pane.set_facecolor('white')
            ax.yaxis.pane.set_facecolor('white')
            ax.zaxis.pane.set_facecolor('white')
            ax.xaxis.pane.set_alpha(0.05)
            ax.yaxis.pane.set_alpha(0.05)
            ax.zaxis.pane.set_alpha(0.05)
            ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.2)  # Lighter grid

            # Remove individual titles as requested

        # Use constrained_layout for better automatic spacing
        plt.tight_layout(pad=2.0, w_pad=2.0, h_pad=2.0)  # Increased padding between subplots
        plt.subplots_adjust(top=0.94, bottom=0.06, left=0.06, right=0.94,
                            wspace=0.2, hspace=0.2)  # Adjusted margins and spacing

        plt.show()


# ------------------ MAIN ------------------
if __name__ == "__main__":
    start = time.time()
    # collect results for both "No Control" and "With Controls"
    results = collect_surfaces_for_strategies(strategies, nu_list, verbose=False)
    plot_infected_surfaces(results, nu_list)
    print(f"Done. Total runtime: {time.time() - start:.1f}s")