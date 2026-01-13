#Cyclic KMC - GKR,SP,VV
#21-12-25

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import csv
import os
from datetime import datetime

import warnings
warnings.filterwarnings(
    "ignore",
    message="The objective has been evaluated at point"
)
warnings.filterwarnings(
    "ignore",
    message="This figure includes Axes that are not compatible with tight_layout"
)

try:
    from skopt import gp_minimize
    from skopt.space import Real
    from skopt.utils import use_named_args
    SKOPT = True
except Exception:
    SKOPT = False

from scipy.optimize import differential_evolution

expcyc = np.array([1,2,3,4,5,10,20,30,40,50,75,100,150,200])

expthick = {
    0.05: np.array([0.05,0.11,0.16,0.21,0.26,0.50,1.00,1.48,1.95,2.40,3.10,3.90,5.80,7.60]),
    0.10: np.array([0.08,0.17,0.25,0.33,0.41,0.79,1.58,2.32,3.05,3.80,5.00,6.30,9.40,12.0]),
    0.20: np.array([0.12,0.25,0.37,0.49,0.61,1.18,2.36,3.45,4.50,5.60,7.40,9.20,13.5,17.8])
}

concentrations = sorted(expthick.keys())
C_ref = concentrations[0]

SEED = 12345
np.random.seed(SEED)

N = 80
d0_nm = 0.3
num_cycles = int(expcyc[-1])

T = 350.0            
kB = 8.617333e-5     

nu0 = 1.0

Ea_ads    = 0.05
Ea_diff   = 0.30
Ea_des    = 0.40
Ea_react  = 0.10

N_REPS_OPT = 3
N_REPS_FINAL = 12

SNAP_CYC = [10,20,50,75,100,150,200]
TMAPCYC=SNAP_CYC
HDISTCYC = [10, 30, 50, 75, 100, 150, 200]

OUTDIR = f"kmc_results_Tdep_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(OUTDIR, exist_ok=True)

def arrprob(Ea):
    return 1.0 - np.exp(-nu0 * np.exp(-Ea / (kB * T)))

def getnn(i, j, N):
    return [((i-1)%N, j), ((i+1)%N, j), (i, (j-1)%N), (i, (j+1)%N)]

def cstats_height(height):
    visited = np.zeros_like(height, dtype=bool)
    largest = 0
    count = 0
    for i in range(height.shape[0]):
        for j in range(height.shape[1]):
            if height[i,j] > 0 and not visited[i,j]:
                q = deque([(i,j)])
                visited[i,j] = True
                size = 1
                while q:
                    x,y = q.popleft()
                    for nx,ny in getnn(x,y,height.shape[0]):
                        if height[nx,ny] > 0 and not visited[nx,ny]:
                            visited[nx,ny] = True
                            q.append((nx,ny))
                            size += 1
                count += 1
                largest = max(largest, size)
    return count, largest


def kmcmultsin(P_ads_base, P_react_base, C, rng):

   
    P_ads_T   = arrprob(Ea_ads)   * (C / C_ref)
    P_diff_T  = arrprob(Ea_diff)
    P_des_T   = arrprob(Ea_des)
    P_react_T = arrprob(Ea_react) * (C / C_ref)

    P_ads   = P_ads_base   * P_ads_T
    P_react = P_react_base * P_react_T

    height = np.zeros((N,N), dtype=int)
    ads = np.zeros((N,N), dtype=int)

    thickness = np.zeros(num_cycles)
    coverage = np.zeros(num_cycles)
    roughness = np.zeros(num_cycles)
    nclusters = np.zeros(num_cycles, dtype=int)
    largest = np.zeros(num_cycles, dtype=int)

    snapshots = {}
    height_dists = {}

    for cycle in range(1, num_cycles+1):

        
        rand = rng.rand(N,N)
        ads[(ads==0) & (rand < P_ads)] = 1

        
        inds = np.argwhere(ads==1)
        rng.shuffle(inds)
        for i,j in inds:
            if rng.rand() < P_diff_T:
                ni,nj = getnn(i,j,N)[rng.randint(4)]
                if ads[ni,nj] == 0:
                    ads[ni,nj] = 1
                    ads[i,j] = 0

        
        rand = rng.rand(N,N)
        ads[(ads==1) & (rand < P_des_T)] = 0

        
        rand = rng.rand(N,N)
        mask = (ads==1) & (rand < P_react)
        height[mask] += 1
        ads[mask] = 0

        
        thickness[cycle-1] = np.mean(height) * d0_nm
        coverage[cycle-1] = np.mean(height > 0)

        hmean = np.mean(height)
        roughness[cycle-1] = np.sqrt(np.mean(height**2) - hmean**2)

        ccount, lsize = cstats_height(height)
        nclusters[cycle-1] = ccount
        largest[cycle-1] = lsize

        if cycle in SNAP_CYC:
            snapshots[cycle] = height.copy()

        if cycle in HDISTCYC:
            height_dists[cycle] = height.copy()

    return dict(
        thickness=thickness,
        coverage=coverage,
        roughness=roughness,
        nclusters=nclusters,
        largest=largest,
        snapshots=snapshots,
        height_dists=height_dists
    )


def kmcmultavg(P_ads_base, P_react_base, C, n_reps, seed_base):

    all_runs = []
    for r in range(n_reps):
        rng = np.random.RandomState(SEED + seed_base + r)
        all_runs.append(kmcmultsin(P_ads_base, P_react_base, C, rng))

    def avg_std(key):
        arr = np.array([r[key] for r in all_runs])
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    result = {}
    for key in ["thickness","coverage","roughness","nclusters","largest"]:
        result[f"{key}_mean"], result[f"{key}_std"] = avg_std(key)

    result["snapshots"] = {c: np.array([r["snapshots"][c] for r in all_runs]) for c in SNAP_CYC}

    thickness_maps = {}
    for c in TMAPCYC:
        h_stack = np.array([r["snapshots"][c] for r in all_runs])
        thickness_maps[c] = np.mean(h_stack, axis=0) * d0_nm

    result["thickness_maps"] = thickness_maps
    result["height_dists"] = {c: np.array([r["height_dists"][c] for r in all_runs]) for c in HDISTCYC}
   
   
    return result


exp_idx = expcyc - 1

def objective(x):
    P_ads_base, P_react_base = x
    mse = 0.0
    for C in concentrations:
        out = kmcmultavg(P_ads_base, P_react_base, C, N_REPS_OPT, int(1000*C))
        sim = out["thickness_mean"][exp_idx]
        mse += np.mean((sim - expthick[C])**2)
    return mse


bounds = [(0.05,0.8),(0.05,0.9)]

if SKOPT:
    """space = [Real(*bounds[0]), Real(*bounds[1])]
    @use_named_args(space)
    def obj_skopt(**p):
        return objective([p[space[0].name], p[space[1].name]])"""
    space = [
    Real(bounds[0][0], bounds[0][1], name="P_ads_base"),
    Real(bounds[1][0], bounds[1][1], name="P_react_base")
    ]

    @use_named_args(space)
    def obj_skopt(**params):
        return objective([
            params["P_ads_base"],
            params["P_react_base"]
        ])

    res = gp_minimize(obj_skopt, space, n_calls=30, random_state=SEED)
    P_ads_best, P_react_best = res.x
else:
    res = differential_evolution(objective, bounds, seed=SEED)
    P_ads_best, P_react_best = res.x


all_results = {
    C: kmcmultavg(P_ads_best, P_react_best, C, N_REPS_FINAL, int(10000*C))
    for C in concentrations
}


plt.figure(figsize=(8,6))
for C in concentrations:
    r = all_results[C]
    plt.plot(r["roughness_mean"], label=f"{C} M")
    plt.fill_between(range(num_cycles),
                     r["roughness_mean"]-r["roughness_std"],
                     r["roughness_mean"]+r["roughness_std"], alpha=0.2)
plt.xlabel("Cycle")
plt.ylabel("RMS roughness (layers)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR,"roughness_vs_cycles.png"), dpi=300)
plt.show()

for C in concentrations:
    r = all_results[C]
    plt.figure(figsize=(10,3))
    for i,c in enumerate(HDISTCYC):
        plt.subplot(1,len(HDISTCYC),i+1)
        h = np.mean(r["height_dists"][c], axis=0).ravel()
        plt.hist(h, bins=30, density=True)
        plt.title(f"{C} M – cycle {c}")
        plt.xlabel("Height (layers)")
        plt.ylabel("P(h)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR,f"height_distribution_{C}M.png"), dpi=300)
    plt.show()


all_snap_vals = []
for C in concentrations:
    snaps = all_results[C]["snapshots"]
    for c in SNAP_CYC:
        snap_mean = np.mean(snaps[c], axis=0)
        all_snap_vals.append(snap_mean)

global_max = max(arr.max() for arr in all_snap_vals) if all_snap_vals else 1.0
if global_max == 0:
    global_max = 1.0

nrows = len(concentrations)
ncols = len(SNAP_CYC)

fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(3*ncols, 3*nrows),
    squeeze=False
)

for iC, C in enumerate(concentrations):
    snaps = all_results[C]["snapshots"]
    for j, cycle in enumerate(SNAP_CYC):
        ax = axes[iC, j]
        snap_mean = np.mean(snaps[cycle], axis=0)
        im = ax.imshow(
            snap_mean / global_max,
            cmap="viridis",
            vmin=0,
            vmax=1
        )
        ax.set_title(f"{C} M – cycle {cycle}")
        ax.axis("off")

cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
fig.colorbar(im, cax=cbar_ax, label="Normalized mean height")

plt.tight_layout(rect=[0, 0, 0.9, 1])
fname = os.path.join(OUTDIR, "snapshot_grid.png")
plt.savefig(fname, dpi=300)
plt.show()

print("Saved snap grid ", fname)


plt.figure(figsize=(8,6))

for C in concentrations:
    H = all_results[C]["thickness_mean"]
    dH = np.diff(H, prepend=0)   

    plt.plot(
        range(1, num_cycles+1),
        dH,
        '-o',
        label=f"{C} M"
    )

plt.xlabel("SILAR cycle")
plt.ylabel("Growth rate dH/dN (nm per cycle)")
plt.title("Cycle-resolved growth rate")
plt.grid(True)
plt.legend()
plt.tight_layout()

fname = os.path.join(OUTDIR, "growth_rate_vs_cycles.png")
plt.savefig(fname, dpi=300)
plt.show()

print("Saved growth rate plot ", fname)

plt.figure(figsize=(8,6))

for C in concentrations:
    w = all_results[C]["roughness_mean"]
    cycles = np.arange(1, num_cycles+1)

    plt.loglog(
        cycles,
        w,
        '-o',
        label=f"{C} M"
    )

plt.xlabel("Cycle (log scale)")
plt.ylabel("RMS roughness w (log scale)")
plt.title("Family–Vicsek roughness scaling")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

fname = os.path.join(OUTDIR, "roughness_scaling_loglog.png")
plt.savefig(fname, dpi=300)
plt.show()

print("Saved rough scaling plot ", fname)


fit_cycles = 15   

beta_results = {}

plt.figure(figsize=(8,6))

for C in concentrations:
    w = all_results[C]["roughness_mean"][:fit_cycles]
    cycles = np.arange(1, fit_cycles+1)

    coeffs = np.polyfit(np.log(cycles), np.log(w), 1)
    beta = coeffs[0]
    beta_results[C] = beta

    plt.plot(
        np.log(cycles),
        np.log(w),
        'o',
        label=f"{C} M (Beta={beta:.2f})"
    )
    plt.plot(
        np.log(cycles),
        np.polyval(coeffs, np.log(cycles)),
        '--'
    )

plt.xlabel("log(Cycle)")
plt.ylabel("log(RMS roughness)")
plt.title("Early-time roughness growth exponent ")
plt.legend()
plt.grid(True)
plt.tight_layout()

fname = os.path.join(OUTDIR, "roughness_exponent_beta.png")
plt.savefig(fname, dpi=300)
plt.show()

print("Extracted roughness exps :")
for C, b in beta_results.items():
    print(f"  {C} M : Beta = {b:.3f}")

plt.figure(figsize=(8,6))

for C in concentrations:
    H = all_results[C]["thickness_mean"]
    theta = all_results[C]["coverage_mean"]

    plt.plot(
        H,
        theta,
        '-o',
        label=f"{C} M"
    )

plt.xlabel("Mean thickness H (nm)")
plt.ylabel("Surface coverage θ")
plt.title("Coverage–Thickness correlation")
plt.grid(True)
plt.legend()
plt.tight_layout()

fname = os.path.join(OUTDIR, "coverage_vs_thickness.png")
plt.savefig(fname, dpi=300)
plt.show()

print("Saved c–t plot ", fname)

tm_dir = os.path.join(OUTDIR, "thickness_maps")
os.makedirs(tm_dir, exist_ok=True)

for C in concentrations:
    maps = all_results[C]["thickness_maps"]
    for cycle, tmap in maps.items():

        
        npy_file = os.path.join(
            tm_dir, f"thickness_map_{C}M_cycle{cycle}.npy"
        )
        np.save(npy_file, tmap)

        
        csv_file = os.path.join(
            tm_dir, f"thickness_map_{C}M_cycle{cycle}.csv"
        )
        np.savetxt(csv_file, tmap, delimiter=",")

print("Saved thickness maps (x,y) in:", tm_dir)
print("Results saved in:", OUTDIR)
