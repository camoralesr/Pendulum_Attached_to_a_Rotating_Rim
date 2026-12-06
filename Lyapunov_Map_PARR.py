import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import Normalize
from numba import njit, prange, set_num_threads
from numba import get_num_threads

# =====================================================
# 1. System parameters & Method parameters
# =====================================================
L = 0.5
k = 0.01
T = 2*np.pi
Tmax = 5000
transientSteps = 30
d0 = 1e-8
dt_target = 0.01
steps_per_T = int(np.ceil(T/dt_target))
dt = T / steps_per_T
nPeriods = int(np.floor(Tmax/T))

# =====================================================
# 2. Initial conditions: grid
# =====================================================
dphi = 0.05
dv = 0.05
phimin = -np.pi - 2*dphi + np.pi/3
phimax =  np.pi + 2*dphi + np.pi/3
vmin = -1.0
vmax = 2.5
phi0v = np.arange(phimin, phimax + dphi/2, dphi)
v0v = np.arange(vmin, vmax + dv/2, dv)
PHI0, V0 = np.meshgrid(phi0v, v0v, indexing="xy")
CI = np.column_stack((PHI0.ravel(), V0.ravel()))

# =====================================================
# 3. Equations of Motion and Variational Equations
# =====================================================
@njit
def dif(y, L, k):
    phi, v, psi, dphi, dv = y
    dy = np.empty(5, dtype=np.float64)
    dy[0] = v
    dy[1] = (-k*np.sin(phi) + L*np.cos(phi - psi))
    dy[2] = 1
    dy[3] = dv
    dy[4] = (-k*np.cos(phi) - L*np.sin(phi - psi)) * dphi
    return dy

# =====================================================
# 4. Fourth-order Runge-Kutta method
# =====================================================
@njit
def rk4(y, h, L, k):
    k1 = dif(y, L, k)
    k2 = dif(y + h*k1/2, L, k)
    k3 = dif(y + h*k2/2, L, k)
    k4 = dif(y + h*k3, L, k)
    return y + h*(k1 + 2*k2 + 2*k3 + k4)/6

# =====================================================
# 5. Maximum Lyapunov Exponent (Benettin)
# =====================================================
@njit
def MLE(phi0, v0, L, k, T, nPeriods, transientSteps, steps_per_T, d0):
    h = T / steps_per_T
    y = np.array([phi0, v0, 0.0, d0/np.sqrt(2.0), d0/np.sqrt(2.0)])
    sumLog = 0.0
    for i in range(nPeriods):                   #Integrar un periodo completo
        for j in range(steps_per_T):
            y = rk4(y, h, L, k)
            dist = np.hypot(y[3], y[4])         # Norma de la perturbación
        if not np.isfinite(dist) or dist <= 0:
            return np.nan
        if i >= transientSteps:                 # Descartar transitorio
            sumLog += np.log(dist / d0)
        factor = d0 / dist                      # Renormalización de Benettin
        y[3] *= factor
        y[4] *= factor
        y[0] = ((y[0] + np.pi) % (2*np.pi)) - np.pi # Ángulo en [-pi, pi)
        y[2] = y[2] % (2*np.pi)                     # Fase periódica
    return sumLog / ((nPeriods - transientSteps)*T)

# =====================================================
# 6. Calculation for all initial conditions
# =====================================================
@njit(parallel=True)
def map(CI, L, k, T, nPeriods, transientSteps, steps_per_T, d0):
    n = CI.shape[0]
    results = np.empty(n, dtype=np.float64)
    for i in prange(n):
        results[i] = MLE(CI[i, 0], CI[i, 1], L, k, T,
                         nPeriods, transientSteps, steps_per_T, d0)
    return results
print("Núcleos Numba:", get_num_threads())
print("Calculando mapa de Lyapunov...")
mle_values = map(CI, L, k, T, nPeriods, transientSteps, steps_per_T, d0)

# =====================================================
# 7. Results Organization
# =====================================================
mle_map = mle_values.reshape(PHI0.shape)
valid = np.isfinite(mle_values)
mleDataClean = np.column_stack((CI[valid, 0], CI[valid, 1], mle_values[valid]))
lambda_min = np.min(mle_values[valid])
lambda_max = np.max(mle_values[valid])

# =====================================================
# 8. Lyapunov Map
# =====================================================
fig, ax = plt.subplots(figsize=(7, 8))
#norm = Normalize(vmin=lambda_min, vmax=lambda_max)
norm = Normalize(vmin=lambda_min, vmax=0.19)
im = ax.pcolormesh(phi0v, v0v, mle_map,
    shading="nearest", cmap="rainbow", norm=norm, rasterized=True)
#ax.set_xlabel(r"$\phi$", fontsize=20)
#ax.set_ylabel(r"$\dot{\phi}$", fontsize=20)
ax.tick_params(axis="both", labelsize=18, direction="in")
ax.set_xlim(phimin, phimax)
ax.set_ylim(vmin, vmax)
ax.text(0.02, 0.98, rf"$\kappa = {k:.2f}$",
        transform=ax.transAxes, fontsize=18, color="white", ha="left", va="top")
ax.text(0.98, 0.98, "(b)", transform=ax.transAxes,
        fontsize=18, color="white", ha="right", va="top")
cbar = fig.colorbar(im, ax=ax, orientation="horizontal", location="top",
                    fraction=0.045, pad=0.07, shrink=1, aspect=30)
cbar.set_ticks(np.linspace(0.0, 0.2, 5))
#cbar.set_ticks(np.linspace(lambda_min, lambda_max, 5))
cbar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
cbar.ax.text(-0.03, 0.65, r"$\lambda_{\max}$",
             transform=cbar.ax.transAxes, fontsize=18, va="center", ha="right")
cbar.ax.xaxis.set_ticks_position("bottom")
cbar.ax.tick_params(axis="x", labelsize=14, direction="out")
ax.set_box_aspect(1)

# =====================================================
# 9. Save figure
# =====================================================
plt.savefig("ML.pdf", format='pdf', bbox_inches="tight", dpi=800)
plt.show()


print("Condiciones iniciales:", len(CI))
print("Periodos:", nPeriods)
print("Pasos por periodo:", steps_per_T)
print("Lambda mínimo:", lambda_min)
print("Lambda máximo:", lambda_max)
