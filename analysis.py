"""
ME 3456 Experiment #3 - Free Vibrations of a Damped SDOF Torsional System
Post-lab analysis.

Data files (damping_Nm_per_rad_per_s  _  mass_distance_cm):
    0_9cm.csv, 0.01_9cm.csv, 0.05_9cm.csv, 0.2_9cm.csv, 0.01_4cm.csv

Signal channel:  actpos1  (rotating disk encoder, raw counts)
                 convert to radians with 2*pi / 16000 counts/rev.

Driving trajectory:  3 short pulses (+/- 50 counts, ~0.23 s wide) at
                     t ~ 0 s, 8 s, 16 s, with the rest of each 8-s window
                     spent in free decay.

For each of the three decay windows we fit damped-sinusoid parameters
via the logarithmic-decrement method, then combine across the three
trials to get mean +/- standard-deviation estimates.
"""
import os, sys, glob
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "Qt5Agg"))
import matplotlib.pyplot as plt

# ============================================================
# System parameters (from lab handout)
# ============================================================
G        = 79e9           # Pa
d_shaft  = 3.15e-3        # m
L        = 0.30           # m
md       = 0.360          # kg    disk mass
mw       = 0.500          # kg    brass weight mass
dw       = 0.050          # m     brass diameter
dd       = 0.200          # m     disk diameter
CPR      = 16000          # counts/rev
RAD_PER_COUNT = 2*np.pi / CPR

# Theoretical torsional spring constant of the shaft
K_theory = np.pi * G * d_shaft**4 / (32 * L)

# Software-prescribed damping (N*m/(rad/s)) from the four loaded config files
C_CMD = {
    "0_9cm":    0.00,
    "0.01_9cm": 0.01,
    "0.05_9cm": 0.05,
    "0.2_9cm":  0.20,
    "0.01_4cm": 0.01,
}
RADIUS = {                # brass-weight center distance from shaft (m)
    "0_9cm":    0.09,
    "0.01_9cm": 0.09,
    "0.05_9cm": 0.09,
    "0.2_9cm":  0.09,
    "0.01_4cm": 0.04,
}

# ============================================================
# Inertia of the rotating assembly (disk + 4 brass weights)
# ============================================================
def mass_moment_of_inertia(r, r_err=0.002):
    """r:  brass-weight center distance from shaft (m).  Returns (J, sigma_J)."""
    Jd      = 0.5 * md * (dd/2)**2
    Jw_self = 0.5 * mw * (dw/2)**2
    Jw_par  = mw * r**2
    J       = Jd + 4*(Jw_self + Jw_par)
    sigma_J = 4 * mw * 2 * r * r_err                 # uncertainty dominated by r
    return J, sigma_J

# ============================================================
# Decay windows (extracted from despos1 pulse timing).  Each command
# pulse ends at ~0.23 s, 8.23 s, 16.23 s; start each window one sample
# later so the heavily-damped first peak (which lives inside the
# ~0.23-0.30 s interval for the c=0.2 case) is captured as a proper
# interior local maximum.
# ============================================================
DECAY_WINDOWS = [(0.22, 7.95), (8.22, 15.95), (16.22, 23.95)]

def segment_decays(df):
    out = []
    for (t0, t1) in DECAY_WINDOWS:
        m = (df.time >= t0) & (df.time <= t1)
        t = df.time.values[m] - t0
        y = df.actpos1.values[m] * RAD_PER_COUNT       # radians
        y = y - np.mean(y[-500:])                      # subtract DC offset
        out.append((t, y))
    return out

# ============================================================
# Robust peak picker & log-decrement analysis for one decay trace
# ============================================================
def find_alternating_peaks(t, y, min_distance_s=0.05, rel_prom=0.03, abs_prom_rad=0.002):
    """Return indices of alternating +/- peaks sorted by time."""
    dt = np.median(np.diff(t))
    distance = max(int(min_distance_s/dt), 3)
    prom = max(rel_prom * np.max(np.abs(y)), abs_prom_rad)
    ppos, _ = find_peaks( y, distance=distance, prominence=prom)
    pneg, _ = find_peaks(-y, distance=distance, prominence=prom)
    all_idx = np.concatenate([ppos, pneg])
    signs   = np.concatenate([ np.ones(len(ppos), int), -np.ones(len(pneg), int)])
    ord_ = np.argsort(all_idx)
    all_idx, signs = all_idx[ord_], signs[ord_]
    if len(all_idx) == 0:
        return np.array([], int), np.array([], int)
    # keep only alternating signs (drop same-sign duplicates -> keep larger)
    keep_idx, keep_sign = [all_idx[0]], [signs[0]]
    for i in range(1, len(all_idx)):
        if signs[i] != keep_sign[-1]:
            keep_idx.append(all_idx[i]); keep_sign.append(signs[i])
        else:
            # same sign -> keep the larger-amplitude one
            if abs(y[all_idx[i]]) > abs(y[keep_idx[-1]]):
                keep_idx[-1]  = all_idx[i]
                keep_sign[-1] = signs[i]
    return np.array(keep_idx, int), np.array(keep_sign, int)

def analyse_decay(t, y):
    idx, signs = find_alternating_peaks(t, y)
    if len(idx) < 2:
        return None
    tp = t[idx]
    Ap = np.abs(y[idx])                                  # positive amplitudes
    # half-period (adjacent alternating peaks) -> doubled gives T_d
    T_halves = np.diff(tp)
    Td_list  = 2 * T_halves
    Td       = float(np.mean(Td_list))
    Td_err   = float(np.std(Td_list, ddof=1)/np.sqrt(len(Td_list))) if len(Td_list)>1 else 0.0
    omega_d  = 2*np.pi / Td

    # half-cycle log decrement pairs (alternating peaks):  delta_half_k
    delta_halves = np.log(Ap[:-1] / Ap[1:])
    delta_pairs  = 2 * delta_halves                      # full-cycle equivalents
    # overall (first-to-last)
    m = len(Ap) - 1                                      # number of half-cycles
    delta_overall = 2 * (1/m) * np.log(Ap[0] / Ap[-1])   # full-cycle delta
    delta_mean    = float(np.mean(delta_pairs))
    delta_std     = float(np.std (delta_pairs, ddof=1)) if len(delta_pairs)>1 else 0.0

    def zeta_from_delta(d):
        return d / np.sqrt((2*np.pi)**2 + d**2)
    zeta_overall = zeta_from_delta(delta_overall)
    zeta_pairs   = zeta_from_delta(delta_pairs)
    zeta_mean    = float(np.mean(zeta_pairs))
    zeta_std     = float(np.std (zeta_pairs, ddof=1)) if len(zeta_pairs)>1 else 0.0
    omega_n      = omega_d / np.sqrt(1 - zeta_overall**2)

    return dict(idx=idx, signs=signs, tp=tp, Ap=Ap,
                Td=Td, Td_err=Td_err, omega_d=omega_d,
                delta_overall=delta_overall, delta_pairs=delta_pairs,
                delta_halves=delta_halves,
                delta_mean=delta_mean, delta_std=delta_std,
                zeta_overall=zeta_overall, zeta_pairs=zeta_pairs,
                zeta_mean=zeta_mean, zeta_std=zeta_std,
                omega_n=omega_n)

# ============================================================
# Master loop over all configuration files
# ============================================================
HERE = os.path.dirname(os.path.abspath(__file__))
files = [p for p in sorted(glob.glob(os.path.join(HERE, "*.csv")))
         if os.path.splitext(os.path.basename(p))[0] in C_CMD]

summary_rows = []
per_trial_rows = []
analysis_store = {}

for path in files:
    name = os.path.splitext(os.path.basename(path))[0]
    r = RADIUS[name]
    J, sigma_J = mass_moment_of_inertia(r)
    df = pd.read_csv(path)
    decays = segment_decays(df)
    trial_results = []
    for k, (t, y) in enumerate(decays):
        res = analyse_decay(t, y)
        if res is None:
            continue
        res["trial"] = k+1
        trial_results.append(res)
        per_trial_rows.append(dict(
            config=name, c_cmd=C_CMD[name], trial=k+1,
            n_peaks=len(res["Ap"]),
            Td=res["Td"], omega_d=res["omega_d"],
            delta_overall=res["delta_overall"],
            zeta_overall=res["zeta_overall"],
            zeta_pairs_mean=res["zeta_mean"],
            zeta_pairs_std=res["zeta_std"],
            omega_n=res["omega_n"],
        ))

    # Per the lab: average all three trials ONLY for the c_t = 0 config
    # (0_9cm, "LabB0"); for every other file use the first trial only.
    if name == "0_9cm":
        trials_used = trial_results
    else:
        trials_used = trial_results[:1]

    Td_arr   = np.array([r["Td"]           for r in trials_used])
    wd_arr   = np.array([r["omega_d"]      for r in trials_used])
    zeta_arr = np.array([r["zeta_overall"] for r in trials_used])
    wn_arr   = np.array([r["omega_n"]      for r in trials_used])

    if len(trials_used) > 1:
        # spread across repeated trials
        def ms(x): return (float(x.mean()), float(x.std(ddof=1)))
        Td_m, Td_s     = ms(Td_arr)
        wd_m, wd_s     = ms(wd_arr)
        zeta_m, zeta_s = ms(zeta_arr)
        wn_m, wn_s     = ms(wn_arr)
    else:
        # single-trial: propagate within-trial uncertainties
        tr      = trials_used[0]
        Td_m    = tr["Td"];    Td_s  = tr["Td_err"]
        wd_m    = tr["omega_d"]
        wd_s    = 2*np.pi * Td_s / Td_m**2 if Td_m > 0 else 0.0
        zeta_m  = tr["zeta_overall"]
        # std of pair-wise zetas, divided by sqrt(N-1), as uncertainty on the mean
        n_pairs = max(len(tr["zeta_pairs"]), 1)
        zeta_s  = tr["zeta_std"] / np.sqrt(n_pairs)
        wn_m    = tr["omega_n"]
        denom   = max(np.sqrt(1 - zeta_m**2), 1e-6)
        wn_s    = np.sqrt((wd_s/denom)**2 +
                          (wd_m*zeta_m*zeta_s/denom**3)**2)

    c_crit     = 2*J*wn_m
    c_crit_err = 2*np.sqrt((wn_m*sigma_J)**2 + (J*wn_s)**2)
    c_t        = zeta_m * c_crit
    c_t_err    = (c_t * np.sqrt((zeta_s/max(zeta_m,1e-12))**2 +
                                (c_crit_err/c_crit)**2)) if zeta_m>0 else 0.0
    K_exp      = J * wn_m**2
    K_exp_err  = np.sqrt((wn_m**2 * sigma_J)**2 + (2*J*wn_m*wn_s)**2)

    summary_rows.append(dict(
        config=name, c_cmd=C_CMD[name], r_cm=100*r, J=J, sigma_J=sigma_J,
        Td=Td_m, Td_err=Td_s,
        omega_d=wd_m, omega_d_err=wd_s,
        zeta=zeta_m, zeta_err=zeta_s,
        omega_n=wn_m, omega_n_err=wn_s,
        c_crit=c_crit, c_crit_err=c_crit_err,
        c_t=c_t, c_t_err=c_t_err,
        K_exp=K_exp, K_exp_err=K_exp_err,
    ))
    analysis_store[name] = dict(decays=decays, trials=trial_results, J=J, r=r)

summary = pd.DataFrame(summary_rows).set_index("config")
per_trial = pd.DataFrame(per_trial_rows)

# ============================================================
# Print tables
# ============================================================
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda v: f"{v:+.5g}")

print("="*92)
print(f"Theoretical shaft torsional spring constant  K_t  = {K_theory:.4f} N*m/rad")
print("="*92)
print("\n--- Per-trial results (each of 3 agitations) ---")
print(per_trial.to_string(index=False))

print("\n--- Per-configuration summary "
      "(0_9cm: mean of 3 trials; every other config: trial 1 only) ---")
print(summary.to_string())

print("\n--- Experimental vs theoretical shaft spring constant ---")
for cfg, row in summary.iterrows():
    pct = 100*(row.K_exp - K_theory)/K_theory
    print(f"  {cfg:10s}  K_exp = {row.K_exp:.4f} +/- {row.K_exp_err:.4f}  "
          f"(theory {K_theory:.4f}, err {pct:+.1f}%)")

print("\n--- Experimental vs commanded damping coefficient ---")
for cfg, row in summary.iterrows():
    print(f"  {cfg:10s}  c_cmd = {row.c_cmd:.3f}   "
          f"c_exp = {row.c_t:.4f} +/- {row.c_t_err:.4f} N*m/(rad/s)")

summary.to_csv  (os.path.join(HERE, "summary.csv"))
per_trial.to_csv(os.path.join(HERE, "per_trial.csv"), index=False)
print(f"\nSaved summary.csv and per_trial.csv in {HERE}")

# ============================================================
# Q3: for the first configuration (0.01_9cm), compute zeta
#     (a) first-to-last-peak     (b) every pair of consecutive peaks
# ============================================================
print("\n" + "="*92)
print("Q3: damping ratio of FIRST configuration (0.01 N*m/(rad/s), 9 cm)")
print("    (a) first-to-last peak,   (b) each pair of consecutive peaks")
print("="*92)
first_cfg = "0.01_9cm"
for tr in analysis_store[first_cfg]["trials"]:
    print(f"\nTrial {tr['trial']}   (N peaks = {len(tr['Ap'])})")
    print(f"  (a) zeta (first/last peak): {tr['zeta_overall']:.5f}   "
          f"full-cycle delta = {tr['delta_overall']:.5f}")
    print(f"  (b) zeta (pair-wise mean):  {tr['zeta_mean']:.5f} +/- {tr['zeta_std']:.5f}")
    print(f"      delta pair values (full-cycle equiv.):  " +
          " ".join(f"{d:.3f}" for d in tr['delta_pairs']))

# ============================================================
# Plots
# ============================================================
for name, stash in analysis_store.items():
    # which trial indices contributed to the reported damping constant
    used_trials = {1, 2, 3} if name == "0_9cm" else {1}
    s = summary.loc[name]
    fig = plt.figure(figsize=(12, 7))
    fig.canvas.manager.set_window_title(f"{name}.csv - free-vibration analysis")
    damp_str, dist_str = name.split("_")
    fig.suptitle(
        f"c_cmd = {damp_str} N*m/(rad/s),  mass distance = {dist_str},   "
        f"J = {stash['J']*1e3:.3f} g*m^2\n"
        f"reported c_t = {s.c_t:.4f} +/- {s.c_t_err:.4f} N*m*s/rad   "
        f"(zeta = {s.zeta:.4f}, omega_n = {s.omega_n:.3f} rad/s)  "
        f"-- trials used: {'1,2,3 avg' if name=='0_9cm' else '1 only'}",
        fontsize=11)
    for k, (t, y) in enumerate(stash["decays"]):
        ax = fig.add_subplot(3, 1, k+1)
        is_used = (k+1) in used_trials
        trace_color = "tab:blue" if is_used else "0.55"
        peak_color  = "tab:red"  if is_used else "0.55"
        ax.plot(t, np.degrees(y), linewidth=0.6, color=trace_color,
                label=f"trial {k+1}" + ("" if is_used else "  (not used)"))
        tr = next((r for r in stash["trials"] if r["trial"] == k+1), None)
        if tr is not None:
            ax.plot(tr["tp"], np.degrees(tr["signs"]*tr["Ap"]),
                    "o", color=peak_color, ms=4,
                    label=(f"peaks  zeta={tr['zeta_overall']:.4f}  "
                           f"T_d={tr['Td']*1000:.1f} ms"))
        ax.set_ylabel("theta (deg)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("time after pulse end (s)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(HERE, f"fig_{name}.png"), dpi=120)

# ============================================================
# Overview figure: full raw data (all 3 trials) per configuration
# ============================================================
order = ["0_9cm", "0.01_9cm", "0.05_9cm", "0.2_9cm", "0.01_4cm"]
fig = plt.figure(figsize=(12, 10))
fig.canvas.manager.set_window_title("Raw data - all configurations, all trials")
fig.suptitle("Raw actpos1 response - full 24 s record "
             "(3 pulse + free-decay agitations per configuration)",
             fontsize=12)
for i, name in enumerate(order):
    path = os.path.join(HERE, name + ".csv")
    df   = pd.read_csv(path)
    t    = df.time.values
    y    = np.degrees(df.actpos1.values * RAD_PER_COUNT)
    ax   = fig.add_subplot(5, 1, i+1)
    ax.plot(t, y, linewidth=0.5, color="tab:blue")
    # mark the start of each pulse for visual reference
    for t_pulse in (0.0, 8.0, 16.0):
        ax.axvline(t_pulse, color="k", linewidth=0.4, alpha=0.25)
    damp_str, dist_str = name.split("_")
    ax.set_ylabel(f"{name}\n(deg)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 24)
    ax.text(0.995, 0.92,
            f"c_cmd = {damp_str} N*m*s/rad,  r = {dist_str}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7))
ax.set_xlabel("time (s)")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(HERE, "fig_all_trials_raw.png"), dpi=120)

# ============================================================
# Q6 BONUS:  analytic ODE solution vs the first trial of the first
#            configuration, starting at the beginning of the SECOND
#            oscillation period.
# ============================================================
print("\n" + "="*92)
print("Q6 BONUS: analytic theta(t) vs measured data (0.01_9cm, trial 1)")
print("="*92)
stash = analysis_store["0.01_9cm"]
t1, y1 = stash["decays"][0]
tr1    = stash["trials"][0]

# "Beginning of the 2nd period" = the second same-sign peak after pulse end.
# Using peak as the start point gives clean initial conditions (theta0, ~zero velocity).
pos_idx = tr1["idx"][tr1["signs"] > 0]
if len(pos_idx) >= 2:
    i_start = pos_idx[1]                 # 2nd positive peak
else:
    i_start = tr1["idx"][1]
t0_cyc  = t1[i_start]
theta0  = y1[i_start]
# velocity via central difference
if i_start > 0 and i_start < len(t1)-1:
    dtheta0 = (y1[i_start+1] - y1[i_start-1]) / (t1[i_start+1] - t1[i_start-1])
else:
    dtheta0 = 0.0

s = summary.loc["0.01_9cm"]
J_val = s.J; zeta = s.zeta; wn = s.omega_n
wd    = wn*np.sqrt(max(1 - zeta**2, 0.0))
A_ = theta0
B_ = (dtheta0 + zeta*wn*theta0) / wd
tt = t1[i_start:] - t0_cyc
theta_theory = np.exp(-zeta*wn*tt)*(A_*np.cos(wd*tt) + B_*np.sin(wd*tt))

print(f"  start time from pulse end:  {t0_cyc:.3f} s")
print(f"  theta(0)            = {np.degrees(theta0):+.3f} deg")
print(f"  dtheta/dt(0)        = {np.degrees(dtheta0):+.3f} deg/s")
print(f"  zeta, wn, wd        = {zeta:.5f}, {wn:.3f} rad/s, {wd:.3f} rad/s")
print(f"  theta(t) = exp(-{zeta*wn:.3f} t) [ {np.degrees(A_):+.3f} cos({wd:.3f} t)"
      f"  +  {np.degrees(B_):+.3f} sin({wd:.3f} t) ] deg")

fig = plt.figure(figsize=(11, 5))
fig.canvas.manager.set_window_title("Q6 bonus - theory vs experiment")
ax = fig.add_subplot(111)
ax.plot(t1 - t0_cyc, np.degrees(y1), color="tab:blue", linewidth=0.6,
        label="measured  (0.01_9cm, trial 1)")
ax.plot(tt, np.degrees(theta_theory), color="tab:red", linewidth=1.3,
        linestyle="--", label="analytic underdamped solution")
ax.axvline(0, color="k", linewidth=0.5)
ax.set_xlim(-0.3, 3.0)
ax.set_xlabel("time from start of 2nd cycle (s)")
ax.set_ylabel("theta (deg)")
ax.set_title("Q6 bonus: analytic theta(t) vs measured free decay")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_bonus.png"), dpi=120)

if "--no-show" not in sys.argv:
    plt.show()
