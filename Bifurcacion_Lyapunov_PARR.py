import numpy as np
from numpy import sin, cos, pi
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter

# -----------------------------------------------------
# 1. System parameters: PARR
# -----------------------------------------------------
delta = 0.1
l = 0.5
T = 2*pi
phi0 = 1
v0 = 2

# -----------------------------------------------------
# 2. Kappa values
# -----------------------------------------------------
kmin = 0
kmax = 1.5
dk = 0.001
ks = np.arange(kmin, kmax + dk/2, dk)
n = len(ks)

# -----------------------------------------------------
# 3. Method parameters
# -----------------------------------------------------
nTrans = 500
nKeep = 500
steps_per_T = 300
dt = T / steps_per_T

# -----------------------------------------------------
# 4. Initial state & unit tangent vector
# -----------------------------------------------------
phi = np.full(n, phi0)
v = np.full(n, v0)
xi = np.full(n, 1.0/np.sqrt(2.0))
eta = np.full(n, 1.0/np.sqrt(2.0))
y = np.concatenate([phi, v, xi, eta])

# -----------------------------------------------------
# 5. Dynamics + variational equations
# -----------------------------------------------------
def dyn(t, y):
    phi = y[:n]
    v = y[n:2*n]
    xi = y[2*n:3*n]
    eta = y[3*n:]
    dphi = v
    dv = (-delta*v - ks*sin(phi) + l*cos(phi - t))
    dxi = eta
    deta = (-(ks*cos(phi) + l*sin(phi - t))*xi - delta*eta)
    return np.concatenate([dphi, dv, dxi, deta])

# -----------------------------------------------------
# 6. Fourth-order Runge-Kutta method
# -----------------------------------------------------
def rk4(f, t, y, h):
    k1 = h*f(t, y)
    k2 = h*f(t + h/2, y + k1/2)
    k3 = h*f(t + h/2, y + k2/2)
    k4 = h*f(t + h, y + k3)
    return y + (k1 + 2*k2 + 2*k3 + k4)/6

# -----------------------------------------------------
# Integration: transient regime
# Integrate the trajectory and its tangent vector at each kappa.
# The phase of the drive repeats exactly at the start of each period.
# -----------------------------------------------------
phi_strobe = np.empty((nKeep, n))
sum_log = np.zeros(n)

for period in range(nTrans + nKeep):
    for step in range(steps_per_T):
        y = rk4(dyn, step * dt, y, dt)
        tangent = y[2*n:].reshape(2, n)
        tangent_norm = np.hypot(tangent[0], tangent[1])
        tangent /= tangent_norm
        if period >= nTrans:
            phi_strobe[period - nTrans] = y[:n] % T
            sum_log += np.log(tangent_norm)
            lambda_max = sum_log / (nKeep * T)
assert np.isfinite(lambda_max).all() and np.isfinite(phi_strobe).all()

# -----------------------------------------------------
# Maximum Lyapunov exponent per unit time
# -----------------------------------------------------
imax = np.argmax(lambda_max)
kappa_at_max = ks[imax]
lambda_at_max = lambda_max[imax]

print(f"Maximum point = " f"({kappa_at_max:.6f}, {lambda_at_max:.6f})")
print(f"{n} valores de κ y {phi_strobe.size} puntos estroboscópicos.")
print(f"Intervalo de λ_max: [{lambda_max.min():.6f}, {lambda_max.max():.6f}]")

# =====================================================
# 8. Bifurcation diagram with MLE
# =====================================================
fig, ax = plt.subplots(figsize=(7, 8))
lambda_min = float(lambda_max.min())
lambda_upper = float(lambda_max.max())
norm = Normalize(vmin=lambda_min, vmax=lambda_upper)
points = ax.scatter(np.tile(ks, nKeep), phi_strobe.ravel(),
                    c=np.tile(lambda_max, nKeep), cmap="rainbow",
                    norm=norm, s=0.05, linewidths=0, rasterized=True)

cbar = fig.colorbar(points, ax=ax, orientation="horizontal", location="top",
                    fraction=0.045, pad=0.05, shrink=1, aspect=30)
cbar.set_ticks(np.linspace(lambda_min, lambda_upper, 6))
cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
cbar.ax.text(-0.03, 0.65, r"$\lambda_{\max}$", transform=cbar.ax.transAxes,
             fontsize=12, va="center", ha="right")
cbar.ax.xaxis.set_ticks_position("bottom")
cbar.ax.tick_params(axis="x", labelsize=8, direction="out")

ax.set_xlabel(r"$\kappa$", fontsize=12)
ax.set_ylabel(r"$\phi$", fontsize=12)
ax.tick_params(axis="both", labelsize=10)
ax.text(0.02, 0.98, rf"$\delta = {delta:g}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=10)
ax.text(0.98, 0.98, rf"$\quad\ell={l:g}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=10)
ax.text(0.98, 0.02, rf"$\kappa_m={kappa_at_max:.3f}$",
        transform=ax.transAxes,ha="right", va="bottom", fontsize=10)
ax.set_box_aspect(0.6)

# =====================================================
# Save figure
# =====================================================
plt.savefig("BifPARR.pdf", format="pdf", bbox_inches="tight", dpi=800)
plt.show()
