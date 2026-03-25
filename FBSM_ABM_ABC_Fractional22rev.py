# ============================================================
# abc_abm_focp_hpv_fbsn_full_rectified.py
# Full ABM–ABC Predictor–Corrector + FBSM for Controlled HPV Model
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
if __name__ == "__main__":
    # Run simulation for all strategies and fractional orders
    results = run_all(strategies, nu_list)

    # Generate summary tables
    summary = generate_summary_table(results, nu_list)

    # Export LaTeX tables
    export_latex_tables(summary, nu_list)

    # Plot time-series grids for key strategies
    key_strategies = ["No Control", "u1+u2+u3", "u1+u2+u3+u4", "u1+u2+u3+u4+u5"]
    key_strat_dict = {k: strategies[k] for k in key_strategies if k in strategies}
    plot_strategy_grid(results, key_strat_dict, nu_list, save_figs=True)

    # Plot barographs
    plot_bar_comparison_objective(results, nu_list)
    plot_bar_final_disease_burden(results, nu_list)

    print("\nAll simulations and plots complete.")