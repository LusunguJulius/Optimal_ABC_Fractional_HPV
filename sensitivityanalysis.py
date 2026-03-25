import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.stats import qmc

# -----------------------------
# Parameters and baseline values
# -----------------------------
param_names = ['beta','theta','mu','omega','kappa1','kappa2','kappa3',
               'alpha','sigma','delta','phi','gamma','epsilon','tau',
               'u1','u2','u3','u4','u5']

baseline = np.array([0.556,0.1,0.1,0.85,0.16,0.81,0.72,
                     0.5,0.981,0.099,0.57,0.005,0.0099,0.9,
                     0,0,0,0,0])  # Controls start at 0

variation = 0.2  # ±20% for natural parameters
n_samples = 5000
n_bootstrap = 1000  # bootstrap samples for 95% CI

# -----------------------------
# LHS Sampling
# -----------------------------
sampler = qmc.LatinHypercube(d=len(baseline))
lhs_unit = sampler.random(n_samples)

param_samples = np.empty_like(lhs_unit)
for i in range(len(baseline)):
    if i < 14:
        param_samples[:, i] = baseline[i] * (1 - variation + 2 * variation * lhs_unit[:, i])
    else:
        param_samples[:, i] = lhs_unit[:, i]  # controls in [0,1]

# -----------------------------
# Vectorized R_c function
# -----------------------------
def Rc_vectorized(params_array):
    beta, theta, mu, omega, kappa1, kappa2, kappa3, alpha, sigma, delta, phi, gamma, epsilon, tau, u1, u2, u3, u4, u5 = params_array.T
    k1 = mu + tau*alpha*(1+u3)
    k2 = mu + sigma*(1+u4)
    k3 = mu + phi + delta*(1+u4)
    k4 = mu + gamma + epsilon*(1+u5)
    term = (1/k1 + kappa1*tau*alpha*(1+u3)/(k1*k2) +
            kappa2*(1-tau)*alpha/(k1*k3) + kappa3*phi*(1-tau)*alpha/(k1*k3*k4))
    return ((1-u1)*beta*(theta+mu) / (theta + mu + omega*(1+u2))) * term

Rc_samples = Rc_vectorized(param_samples)

# -----------------------------
# Compute PRCC
# -----------------------------
def compute_prcc(params, Rc_vals):
    ranked_params = np.apply_along_axis(rankdata, 0, params)
    ranked_Rc = rankdata(Rc_vals)
    prccs = []
    for i in range(ranked_params.shape[1]):
        r, _ = spearmanr(ranked_params[:, i], ranked_Rc)
        prccs.append(r)
    return np.array(prccs)

prcc_mean = compute_prcc(param_samples, Rc_samples)

# -----------------------------
# Bootstrap for 95% CI
# -----------------------------
bootstrap_prcc = np.zeros((n_bootstrap, len(param_names)))
for b in range(n_bootstrap):
    idx = np.random.choice(n_samples, n_samples, replace=True)
    bootstrap_prcc[b, :] = compute_prcc(param_samples[idx, :], Rc_samples[idx])

ci_lower = np.percentile(bootstrap_prcc, 2.5, axis=0)
ci_upper = np.percentile(bootstrap_prcc, 97.5, axis=0)

# -----------------------------
# Create LaTeX table
# -----------------------------
df_table = pd.DataFrame({
    'Parameter': param_names,
    'Mean Sensitivity': prcc_mean,
    '95% CI Lower Bound': ci_lower,
    '95% CI Upper Bound': ci_upper
})

latex_table = df_table.to_latex(index=False, float_format="%.6f",
                                caption=("Sensitivity of the controlled reproduction number $R_c$ "
                                         "with respect to model parameters, showing mean PRCC values "
                                         "and 95\\% confidence intervals based on bootstrap resampling."),
                                label="tab:Rc_sensitivity")

with open("Rc_sensitivity_with_CI.tex", "w") as f:
    f.write(latex_table)

print(latex_table)
# -----------------------------
# Plot PRCC Sensitivity Indices (Colored + LaTeX + Grid)
# -----------------------------
import matplotlib.pyplot as plt

# LaTeX labels
latex_labels = [r'$\beta$', r'$\theta$', r'$\mu$', r'$\omega$',
                r'$\kappa_1$', r'$\kappa_2$', r'$\kappa_3$',
                r'$\alpha$', r'$\sigma$', r'$\delta$', r'$\phi$',
                r'$\gamma$', r'$\epsilon$', r'$\tau$',
                r'$u_1$', r'$u_2$', r'$u_3$', r'$u_4$', r'$u_5$']

# Sort by absolute PRCC magnitude
sorted_indices = np.argsort(np.abs(prcc_mean))[::-1]
sorted_labels = np.array(latex_labels)[sorted_indices]
sorted_prcc = prcc_mean[sorted_indices]
sorted_ci_lower = ci_lower[sorted_indices]
sorted_ci_upper = ci_upper[sorted_indices]

# Asymmetric error bars
error_lower = sorted_prcc - sorted_ci_lower
error_upper = sorted_ci_upper - sorted_prcc
error = np.vstack((error_lower, error_upper))

# Colors based on sign
colors = ['tab:red' if val > 0 else 'tab:blue' for val in sorted_prcc]

plt.figure()
plt.barh(sorted_labels, sorted_prcc, xerr=error, color=colors)
plt.axvline(0)
plt.xlabel("PRCC")
plt.ylabel("Parameters")
#plt.title(r"Global Sensitivity of $R_c$ (PRCC with 95\% CI)")

# Add grid
plt.grid(True, which='both', axis='both', linestyle='--', linewidth=0.5)

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()