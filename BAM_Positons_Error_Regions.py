import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv, det
import healpy as hp
import sys

plt.rcParams["font.size"] = 12

# Suppress divide-by-zero warnings in the likelihood calculations (these can happen when the expected counts are very low, but they don't cause any issues for our purposes)
np.seterr(divide="ignore")
np.seterr(invalid="ignore")

# =========================================================
# BAM localization-area CDFs using the same logN-S style
# prompt-flux framework as the GRB yield script
#
# Outputs:
#   BAM_Localization_CDF_LogNS.png
#
# Curves:
#   Long GRBs:  50% and 90% confidence areas
#   Short GRBs: 50% and 90% confidence areas
#
# Uses:
#   - same style of logN-S prompt-flux sampling
#   - same BAM 8-detector ring geometry
#   - count-space Fisher-matrix localization proxy
# =========================================================

# -----------------------------
# 1. HARDWARE / ASSUMPTIONS
# -----------------------------
DET_AREA_GBM = 123.0            # cm^2 per GBM detector (126.7 cm^2 geometric)
#DET_AREA_BAM = 425.0           # cm^2 per BAM detector (604.8 cm2 geometric)
DET_AREA_BAM = 477.0            # cm^2 per BAM detector geometrically scaled from GBM
DET_AREA = None                 # cm^2 per detector (default to BAM)
# BG_FLUX_BAM = 4.0             # counts cm^-2 s^-1
# BG_FLUX_BAM = 2.78            # photons cm^-2 s^-1
BG_FLUX_GBM = 2.8               # photons cm^-2 s^-1
BG_FLUX = None                  # counts cm^-2 s^-1
BG_FLUX_BAM = 892/477.          # counts cm^-2 s^-1 (Glowbug background, scaled to BAM) 
# BG_FLUX_L2 = 10.0             # counts cm^-2 s^-1
SIGMA_SYS_DEG = 1.0             # systematic localization floor

# Trigger integrations (From GBM)
T_LONG = 1.024
T_SHORT = 0.064


# logN-S slopes to explore
# SLOPES = [0.7, 1.1]
SLOPES = [1.2]              # GBM slope

# Prompt peak-flux range in 
P_MIN = 0.1
P_MAX = 1000.0

# Number of simulated bursts per population
N_SIM_LONG = 30000
N_SIM_SHORT = 30000

# MOXI / raster reference areas
MOXI_FOV_AREA = 250.0
RASTER1_AREA = 500.0
RASTER2_AREA = 1400.0

OUTFILE = "BAM_Localization_CDF_LogNS.png"

np.random.seed(42)

# -----------------------------
# 2. GEOMETRY
# -----------------------------
def get_vectors_bam8():
    vecs = []
    tilt = np.radians(45.0)
    for i in range(8):
        az = np.radians(i * 45.0)
        x = np.sin(tilt) * np.cos(az)
        y = np.sin(tilt) * np.sin(az)
        z = -np.cos(tilt)   # anti-Sun pointing convention
        vecs.append([x, y, z])

    # DET_AREA_BAM = 425.0          # cm^2 per BAM detector
    return np.array(vecs)

def get_vectors_bam6():
    vecs = []
    tilt = np.radians(45.0)
    for i in range(6):
        az = np.radians(i * 60.0)
        x = np.sin(tilt) * np.cos(az)
        y = np.sin(tilt) * np.sin(az)
        z = -np.cos(tilt)   # anti-Sun pointing convention
        vecs.append([x, y, z])

    # DET_AREA_BAM = 425.0          # cm^2 per BAM detector
    return np.array(vecs)

def get_vectors_bam4():
    vecs = []
    tilt = np.radians(45.0)
    for i in range(4):
        az = np.radians(i * 90.0)
        x = np.sin(tilt) * np.cos(az)
        y = np.sin(tilt) * np.sin(az)
        z = -np.cos(tilt)   # anti-Sun pointing convention
        vecs.append([x, y, z])

    # DET_AREA_BAM = 425.0          # cm^2 per BAM detector
    return np.array(vecs)

def dms_to_deg(value):
    parts = [float(v) for v in str(value).split(":")]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        deg, minute = parts
        sec = 0.0
    else:
        deg, minute, sec = parts

    sign = -1.0 if deg < 0 else 1.0
    return sign * (abs(deg) + minute / 60.0 + sec / 3600.0)

def get_vectors_gbm():
    pointings = {
        '01': ('0:0:0', '5:0:0'),
        '02': ('30:0:0', '20:0:0'),
        '03': ('60:0:0', '35:0:0'),
        '04': ('90:0:0', '10:0:0'),
        '05': ('120:0:0', '25:0:0'),
        '06': ('150:0:0', '40:0:0'),
        '07': ('180:0:0', '15:0:0'),
        '08': ('210:0:0', '30:0:0'),
        '09': ('240:0:0', '45:0:0'),
        '10': ('270:0:0', '20:0:0'),
        '11': ('300:0:0', '35:0:0'),
        '12': ('330:0:0', '50:0:0'),
    }

    # DET_AREA_BAM = DET_AREA_GBM  # Override the BAM effective area to match GBM for this simulation
    return pointings_to_vecs(pointings)

def pointings_to_vecs(pointings):
    vecs = []
    for _, (az_str, alt_str) in pointings.items():
        az = np.radians(dms_to_deg(az_str))
        alt = np.radians(dms_to_deg(alt_str))

        # Standard local-horizontal conversion: x/y define the azimuth around the z-axis,
        # and z is the altitude above the local horizon. We flip the z-sign to match
        # the anti-Sun convention used elsewhere in this script.
        x = np.cos(alt) * np.cos(az)
        y = np.cos(alt) * np.sin(az)
        z = -np.sin(alt)
        vecs.append([x, y, z])

    return np.array(vecs)

def response_cosine(angle_deg):
    return np.maximum(np.cos(np.radians(angle_deg)), 0.0)

def get_sky_vectors_healpix(nside=128, nest=False):
    npix = hp.nside2npix(nside)
    vecs = []

    for ipix in range(npix):
        theta, phi = hp.pix2ang(nside, ipix, nest=nest)

        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = -np.cos(theta) 

        vecs.append([x, y, z])

    return np.array(vecs)

# -----------------------------
# 3. LOGN-S SAMPLER
# -----------------------------
def sample_peak_flux(n, pmin=P_MIN, pmax=P_MAX, slope=0.8, plot=False):
    """
    Sample peak fluxes from cumulative logN-S:
        N(>P) ~ P^(-slope)
    corresponding differential:
        dN/dP ~ P^(-(slope+1))
    """
    u = np.random.random(n)
    s = slope

    flux = pmin * (1.0 - u * (1.0 - (pmin / pmax) ** s)) ** (-1.0 / s)

    if plot is True:
        # Sort flux from high to low and compute cumulative count N(>S)
        flux_sorted = np.sort(flux)[::-1]
        cum_n = np.arange(1, len(flux_sorted) + 1)
        logS = np.log10(flux_sorted)
        logN = np.log10(cum_n)

        plt.figure(figsize=(6, 4))
        plt.step(logS, logN, color="tab:blue")
        plt.xlabel("log S")
        plt.ylabel("log N")
        plt.title("Cumulative logN-logS")
        plt.grid(alpha=0.3)
        plt.show()

    return flux

def peak_flux(n, pmin=P_MIN, pmax=P_MAX, dn=0.01):
    flux = np.arange(pmin, pmax, dn)

    n = int(n / len(flux)) + 1
    flux = np.tile(flux, n)

    print("\nSimulating %d bursts with peak fluxes from %.1f to %.1f ph cm^-2 s^-1" % (len(flux), pmin, pmax))

    return flux

def peak_flux_log(n, pmin=P_MIN, pmax=P_MAX, dn=0.01):
    if not (0 < pmin < pmax):
        raise ValueError("Require 0 < pmin < pmax")
    if dn <= 0:
        raise ValueError("dn must be positive")

    flux_grid = 10.0 ** np.arange(
        np.log10(pmin), np.log10(pmax), dn
    )

    # Repeat the grid and trim to exactly n bursts
    repeats = int(np.ceil(n / len(flux_grid)))
    flux = np.tile(flux_grid, repeats)[:n]

    print(
        "\nSimulating %d bursts with peak fluxes from "
        "%.3g to %.3g ph cm^-2 s^-1"
        % (len(flux), pmin, pmax)
    )

    return flux    

# -----------------------------
# 4. LOCALIZATION ENGINE
# -----------------------------
def localize_population(peak_fluxes, t_int, vectors, sys_deg=SIGMA_SYS_DEG, trigger_threshold=4, n_triggers=2, sun_cut=False, Z_mod=1.0):
    sigma_deg = []
    fluxes = []
    trigger_index = []
    number_of_untriggered_bursts = 0
    i = 0

    # print("Using background flux = %.1f counts cm^-2 s^-1" % BG_FLUX)
    # print("Using detector area = %.1f cm^2" % DET_AREA)
    # print("Using trigger threshold = %.1f sigma" % trigger_threshold)
    # print("Using %d detectors to trigger" % n_triggers)
    # print("Using Sun cut = %s" % sun_cut)
    # print("Using systematic localization floor = %.1f deg" % sys_deg)
    # print("Using integration time = %.3f s" % t_int)

    for peak_flux in peak_fluxes:
        # Random isotropic sky direction
        v = np.random.normal(size=3)
        v /= np.linalg.norm(v)

        # BAM accessible sky cut: keep anti-Sun hemisphere-ish
        if sun_cut:
            if v[2] > -0.17:
                continue

        cosang = np.clip(np.dot(vectors, v), -1.0, 1.0)
        inc = np.degrees(np.arccos(cosang))
        resp = response_cosine(inc)

        # Require at least n_triggers illuminated detectors
        if np.sum(resp > 0.05) < n_triggers:
            continue

        # Source and background counts
        src_counts = peak_flux * DET_AREA * resp * t_int
        bg_counts = BG_FLUX * DET_AREA * t_int * np.ones_like(resp)
        var = src_counts + bg_counts

        # Find the significance of the source counts above the background (Measured background)
        Z = ((src_counts + bg_counts) - bg_counts) / ((src_counts + bg_counts) + bg_counts)**0.5

        # modify the significance to account for different significance calculations (e.g., using a different background model)
        Z = Z * Z_mod

        # Find the significance of the source counts above the background (known background)
        # Z = src_counts / np.sqrt(var)

        # alpha = 0.064 / 1s
        # Z = src_counts / np.sqrt(src_counts + bg_counts + alpha**2 * bg_counts)

        # Determine how many detectors would have triggered on this burst
        n_triggered_detectors = np.sum(Z >= trigger_threshold)

        # Skip the burst if less than two detectors would have triggered
        if n_triggered_detectors >= n_triggers:
            trigger_index.append(i)
        else:
            number_of_untriggered_bursts += 1

        # Finite-difference Fisher matrix in two tangent directions
        delta = 0.01
        v_dx = v + np.array([delta, 0.0, 0.0]); v_dx /= np.linalg.norm(v_dx)
        v_dy = v + np.array([0.0, delta, 0.0]); v_dy /= np.linalg.norm(v_dy)

        cosang_dx = np.clip(np.dot(vectors, v_dx), -1.0, 1.0)
        cosang_dy = np.clip(np.dot(vectors, v_dy), -1.0, 1.0)

        resp_dx = response_cosine(np.degrees(np.arccos(cosang_dx)))
        resp_dy = response_cosine(np.degrees(np.arccos(cosang_dy)))

        dSdx = peak_flux * DET_AREA * t_int * (resp_dx - resp) / delta
        dSdy = peak_flux * DET_AREA * t_int * (resp_dy - resp) / delta

        mask = resp > 0.01
        if np.sum(mask) < n_triggers:
            continue

        Fxx = np.sum((dSdx[mask] ** 2) / var[mask])
        Fyy = np.sum((dSdy[mask] ** 2) / var[mask])
        Fxy = np.sum((dSdx[mask] * dSdy[mask]) / var[mask])

        detF = Fxx * Fyy - Fxy ** 2
        if detF <= 1e-12:
            continue

        cov = inv(np.array([[Fxx, Fxy], [Fxy, Fyy]]))
        sigma_stat_deg = np.sqrt(np.sqrt(det(cov))) * 57.2958
        sigma_tot_deg = np.sqrt(sigma_stat_deg ** 2 + sys_deg ** 2)
        sigma_deg.append(sigma_tot_deg)
        fluxes.append(peak_flux)
        i = i + 1

    print("\nTotal number of bursts = %d" % len(peak_fluxes))
    print("Total number of triggered bursts = %d" % len(trigger_index))
    print("Total fraction of triggered bursts = %.1f%%" % (100 * len(trigger_index) / (len(trigger_index) + number_of_untriggered_bursts)))

    return np.array(sigma_deg), np.array(fluxes), trigger_index

def localize_population_likelihood(peak_fluxes, t_int, vectors, sys_deg=SIGMA_SYS_DEG, verbose=False, plot=False, trigger_threshold=25, sun_cut=False):
    areas50_deg2 = []
    areas90_deg2 = []
    fluxes = []
    trigger_index = []
    ts_values = []
    number_of_untriggered_bursts = 0

    nside = 128
    vectors_sky_grid = get_sky_vectors_healpix(nside=nside)

    sys_area50_deg2 = 4.352139409204894     # sigma_sys_deg = 1 @ 50%
    sys_area90_deg2 = 14.46802691305953     # sigma_sys_deg = 1 @ 90%

    m = 0
    n = 0

    for peak_flux in peak_fluxes:

        m = m + 1.

        # Random isotropic sky direction
        v = np.random.normal(size=3)
        v /= np.linalg.norm(v)

        # BAM accessible sky cut: keep anti-Sun hemisphere-ish 
        # This trims about 9.8° beyond the hemisphere boundary, leaving roughly 41.5% of the full sky, or about 5.2 sr
        if sun_cut:
            if v[2] > -0.17:
                continue

        # A perfect anti-Sun hemisphere 
        # if v[2] <= 0:
        #     continue

        # Compute the response for the true position
        cosang = np.clip(np.dot(vectors, v), -1.0, 1.0)
        inc = np.degrees(np.arccos(cosang))
        resp = response_cosine(inc)

        # Require at least two illuminated detectors
        if np.sum(resp > 0.05) < 2:
            continue

        # Source and background counts using the true position 
        src_counts = peak_flux * DET_AREA * resp * t_int
        bg_counts = BG_FLUX * DET_AREA * t_int * np.ones_like(resp)
        var = src_counts + bg_counts

        # Standard deviations for the likelihood calculations
        sigma_data = np.sqrt(src_counts + bg_counts)
        sigma_background = np.sqrt(bg_counts)

        # Compute the detector angles for each point in the sky grid using matrix operations
        cosang = np.clip(vectors @ vectors_sky_grid.T, -1.0, 1.0)         # Shape: (8, Nsky)

        # Apply the response function 
        resp_sky_grid = np.maximum(cosang, 0.0)     # Shape: (8, Nsky)

        # Transpoese to shape (Nsky, 8) for likelihood calculations
        resp_sky_grid = resp_sky_grid.T

        # Expected source counts for each point in the sky grid
        s_counts_sky =  peak_flux * DET_AREA * np.array(resp_sky_grid) * t_int

        # Probability of measuring the observed data in the presence of a particular true signal (s_counts_sky != 0)
        p_H1 = (1.0 / (np.sqrt(2*np.pi) * sigma_data)) * np.exp(-1 * (src_counts - s_counts_sky)**2 / (2 * sigma_data**2))

        # The probability of measuring the observed data in noise alone (s_counts_sky = 0)
        p_H0 = (1.0 / (np.sqrt(2*np.pi) * sigma_background)) * np.exp(-1 * (src_counts)**2 / (2 * sigma_background**2))

        # Compute the total log-likelihood ratio for each point in the sky grid by summing over the detectors
        logL_H1 = np.sum(np.log(p_H1), axis=1)
        logL_H0 = np.sum(np.log(p_H0))  
        log_likelihood_ratio_total = logL_H1 - logL_H0  # The equivelent of p_H1/p_H0

        # Convert log-likelihood ratio to posterior probability over the sky grid, assuming a uniform (no) prior
        logpost = log_likelihood_ratio_total - np.max(log_likelihood_ratio_total)

        # Define a test statistic to see if this burst would have triggered the localization in a real analysis
        ts = 2.0 * log_likelihood_ratio_total
        # print(f"SQRT(Max TS) = {np.sqrt(np.max(ts)):.2f}")
        if np.max(ts) >= trigger_threshold:
            trigger_index.append(n)
        else:
            number_of_untriggered_bursts += 1

        # Store the TS values
        ts_max = np.max(ts)
        if np.isfinite(ts_max) == False:
            ts_max = np.inf
            
        # ts_values.append(np.max(ts))
        ts_values.append(ts_max)

        # convert to linear space
        post = np.exp(logpost)

        # normalize to sum to 1 over pixels
        post /= np.sum(post)

        # Get the posterior probability thresholds corresponding to the 50% and 90% credible regions
        thr50, thr90 = credible_levels_from_posterior(post, levels=(0.5, 0.9))

        # Build masks
        mask50 = post >= thr50
        mask90 = post >= thr90

        # Get the pixel area
        pix_area_deg2 = hp.nside2pixarea(nside, degrees=True)

        # Get the 50% and 90% areas
        area50_deg2 = (mask50.sum() * pix_area_deg2) + sys_area50_deg2
        area90_deg2 = mask90.sum() * pix_area_deg2 + sys_area90_deg2

        # Append the list of areas
        areas50_deg2.append(area50_deg2)   
        areas90_deg2.append(area90_deg2)   

        # Append the list of peak fluxes
        fluxes.append(peak_flux)


        if verbose == True:
            print(f"50% credible region area = {area50_deg2:.2f} deg^2")
            print(f"90% credible region area = {area90_deg2:.2f} deg^2")

        if plot == True:
            plot_tsmap(log_likelihood_ratio_total)

        # if plot == True:
        #     hp.mollview(
        #         post,
        #         title="Sky Posterior",
        #         unit="Posterior probability per pixel",
        #         norm="log",
        #         cmap="viridis"
        #     )

        #     plt.show()

        n = n + 1

        sys.stdout.write("Progress: %d%%   \r" % ((m)/len(peak_fluxes) * 100) )
        sys.stdout.flush()

    print("\nTotal number of simulated bursts = %d" % len(peak_fluxes))
    print("Total number of bursts surviving Sun cut = %d" % n)
    print("Total number of triggered bursts = %d" % len(trigger_index))
    # print("Total fraction of triggered bursts = %.1f" % (len(trigger_index) / total_n))
    print("Total fraction of triggered bursts surviving Sun cut = %.1f" % (len(trigger_index) / n))

    # return np.array(areas50_deg2), np.array(areas90_deg2), np.array(fluxes), np.array(trigger_index)
    return np.array(areas50_deg2), np.array(areas90_deg2), np.array(fluxes), np.array(ts_values)
    
def area_from_sigma(sig_deg, conf="50"):
    factor = 1.177 if conf == "50" else 2.146
    return np.pi * (sig_deg * factor) ** 2

def cdf(arr):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    x = np.sort(arr)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y

def print_fractions(label, arr):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    print(f"\n{label}")
    print(f"  <= {MOXI_FOV_AREA:.0f} deg^2  : {100*np.mean(arr <= MOXI_FOV_AREA):.1f}%")
    print(f"  <= {RASTER1_AREA:.0f} deg^2 : {100*np.mean(arr <= RASTER1_AREA):.1f}%")
    print(f"  <= {RASTER2_AREA:.0f} deg^2: {100*np.mean(arr <= RASTER2_AREA):.1f}%")

def credible_levels_from_posterior(post, levels=(0.5, 0.9)):
    post = np.asarray(post)
    
    # sort pixels from highest posterior to lowest
    idx_sort = np.argsort(post)[::-1]
    post_sort = post[idx_sort]
    
    # cumulative probability
    cumsum = np.cumsum(post_sort)
    
    # probability threshold for each credible region
    thresholds = []
    for level in levels:
        i = np.searchsorted(cumsum, level)
        thresholds.append(post_sort[i])
    
    return thresholds

def plot_tsmap(log_likelihood_ratio_total):
    
    # Plot the TS map, which is -2 times the log-likelihood ratio (up to a constant shift)
    ts_map = -2.0 * (log_likelihood_ratio_total - np.max(log_likelihood_ratio_total))

    # Step 1: plot the TS map in Mollweide projection
    hp.mollview(ts_map, title="-2ΔlogL", unit="-2ΔlogL", cmap="viridis")

    # Step 2: get projected map grid (this is the key trick)
    proj = hp.projector.MollweideProj()
    img = proj.projmap(ts_map, lambda x, y, z: hp.vec2pix(hp.npix2nside(len(ts_map)), x, y, z))

    # Step 3: build coordinate grid
    ny, nx = img.shape
    x = np.linspace(-np.pi, np.pi, nx)
    y = np.linspace(-np.pi/2, np.pi/2, ny)
    X, Y = np.meshgrid(x, y)

    # Step 4: overlay contours
    plt.contour(
        X, Y, img,
        levels=[1.386, 4.605],   # 50% and 90%
        colors=["red", "red"],
        linewidths=1,
        linestyles=["--", ":"])

    plt.show()


# -----------------------------
# 5. RUN
# -----------------------------
def main(N=None, trigger_threshold=4, det='bam6', method='fisher', t_long=T_LONG, t_short=T_SHORT, 
         n_triggers=2, duty_cycle=1.0, sun_cut=True, pmin=None, pmax=None, slope=None):

    global DET_AREA, BG_FLUX

    if det == 'bam6' or det == 'bam4':
        DET_AREA = DET_AREA_BAM
        BG_FLUX = BG_FLUX_BAM
    if det == 'gbm':
        DET_AREA = DET_AREA_GBM
        BG_FLUX = BG_FLUX_GBM

    print("\nCurrent Configuration:\n")
    print(f"  { 'BAM' if det == 'bam6' or det == 'bam4' else 'GBM' } effective area = {DET_AREA} cm^2")
    print(f"  Background flux = {BG_FLUX} counts cm^-2 s^-1")
    print(f"  Systematic localization floor = {SIGMA_SYS_DEG} deg")
    print(f"  Trigger threshold = %.1f sigma" % trigger_threshold)
    print(f"  Sun cut = {sun_cut}")
    print(f"  Duty cycle = {duty_cycle}")
    print(f"  Trigger integration LGRBs = {t_long} s")
    print(f"  Trigger integration SGRBs = {t_short} s")

    if N is None:
        N = N_SIM_LONG
        N = N_SIM_SHORT

    if pmin is not None:
        global P_MIN
        P_MIN = pmin

    if pmax is not None:
        global P_MAX
        P_MAX = pmax

    if det == 'bam6':
        vectors = get_vectors_bam6()

    elif det == 'bam4':
        vectors = get_vectors_bam4()

    elif det == 'gbm':
        vectors = get_vectors_gbm()

    else:
        raise ValueError("Invalid detector type. Choose 'bam6', 'bam4', or 'gbm'.")

    if slope is not None:
        global SLOPES
        SLOPES = [slope]

    # fig, axes = plt.subplots(1, len(SLOPES), figsize=(13, 5.5), sharey=True)
    fig, axes = plt.subplots(1, len(SLOPES), sharey=True)

    if len(SLOPES) == 1:
        axes = [axes]

    for ax, slope in zip(axes, SLOPES):

        print(f"\nSimulating populations with logN-S slope = {slope:.1f}...")

        long_fluxes = sample_peak_flux(N, slope=slope, pmin=pmin)
        short_fluxes = sample_peak_flux(N, slope=slope, pmin=pmin*10)

        # long_fluxes = peak_flux_log(N)
        # short_fluxes = peak_flux_log(N)

        if method == 'likelihood':

            print("\nLocalizing long GRBs with likelihood method...")
            long50, long90, long_fluxes, long_ts = localize_population_likelihood(long_fluxes, t_long, vectors, trigger_threshold=trigger_threshold**2)

            print("\nLocalizing short GRBs with likelihood method...")
            short50, short90, short_fluxes, short_ts = localize_population_likelihood(short_fluxes, t_short, vectors, trigger_threshold=trigger_threshold**2)

            trigger_index_long = np.where(long_ts >= trigger_threshold)[0]
            trigger_index_short = np.where(short_ts >= trigger_threshold)[0]

            long50_all = long50.copy()
            long50 = long50[trigger_index_long]
            long90_all = long90.copy()
            long90 = long90[trigger_index_long]

            short50_all = short50.copy()
            short50 = short50[trigger_index_short]
            short90_all = short90.copy()
            short90 = short90[trigger_index_short]

            print("\nPeak flux for all long GRBs = %.2f" % long_fluxes.mean())
            print("Peak flux for triggered long GRBs = %.2f" % long_fluxes[trigger_index_long].mean())
            print("\nPeak flux for all short GRBs = %.2f" % short_fluxes.mean())
            print("Peak flux for triggered short GRBs = %.2f" % short_fluxes[trigger_index_short].mean())
            
        else:

            sig_long, long_fluxes, trigger_index_long = localize_population(long_fluxes, t_long, vectors, 
            trigger_threshold=trigger_threshold, n_triggers=n_triggers, sun_cut=sun_cut)

            sig_short, short_fluxes, trigger_index_short = localize_population(short_fluxes, t_short, vectors, 
            trigger_threshold=trigger_threshold, n_triggers=n_triggers, sun_cut=sun_cut)

            sig_long_all = sig_long.copy()
            sig_long = sig_long[trigger_index_long]
            sig_short_all = sig_short.copy()
            sig_short = sig_short[trigger_index_short]

            long50 = area_from_sigma(sig_long, "50")
            long90 = area_from_sigma(sig_long, "90")
            long90_all = area_from_sigma(sig_long_all, "90")
            short50 = area_from_sigma(sig_short, "50")
            short90 = area_from_sigma(sig_short, "90")
            short90_all = area_from_sigma(sig_short_all, "90")

        print("\nAverage 90%% localization error (all long GRBs) = %.2f deg" % np.nanmean(long90_all))
        print("Average 90%% localization error (triggered long GRBs) = %.2f deg" % np.nanmean(long90))

        print("\nAverage 90%% localization error (all short GRBs) = %.2f deg" % np.nanmean(short90_all))
        print("Average 90%% localization error (triggered short GRBs) = %.2f deg\n" % np.nanmean(short90))

        print_fractions(f"Long GRBs, slope={slope:.1f}, 50%", long50)
        print_fractions(f"Long GRBs, slope={slope:.1f}, 90%", long90)
        print_fractions(f"Short GRBs, slope={slope:.1f}, 50%", short50)
        print_fractions(f"Short GRBs, slope={slope:.1f}, 90%", short90)

        for arr, label, color, ls in [
            (long50, "Long GRBs (50%)", "tab:blue", "-"),
            (long90, "Long GRBs (90%)", "tab:blue", "--"),
            (short50, "Short GRBs (50%)", "tab:red", "-"),
            (short90, "Short GRBs (90%)", "tab:red", "--"),
        ]:
            x, y = cdf(arr)
            ax.step(x, y, where="post", label=label, color=color, linestyle=ls, linewidth=2.3)

        ax.axvline(MOXI_FOV_AREA, color="green", linestyle=":", linewidth=2)
        ax.axvline(RASTER1_AREA, color="orange", linestyle=":", linewidth=2)
        ax.axvline(RASTER2_AREA, color="red", linestyle=":", linewidth=2)

        ax.axvspan(1, MOXI_FOV_AREA, color="green", alpha=0.05, label="Single MOXI pointing")
        ax.axvspan(MOXI_FOV_AREA, RASTER1_AREA, color="orange", alpha=0.04, label="One raster-equivalent")
        ax.axvspan(RASTER1_AREA, RASTER2_AREA, color="red", alpha=0.03, label="Extended raster")

        ax.set_xscale("log")
        ax.set_xlim(1, 1e5)
        ax.set_ylim(0, 1.05)
        ax.set_title(rf"logN-logS slope $s={slope:.1f}$")
        ax.set_xlabel("Localization confidence region (deg$^2$)")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel("Cumulative fraction of localized GRBs")
    axes[0].legend(loc="lower right", fontsize=12)
    # plt.suptitle("Cumulative BAM localization-area distribution", fontsize=14)
    plt.tight_layout()


    # Define the bins
    bins = np.linspace(np.log10(P_MIN), np.log10(P_MAX), 500)

    # Histogram of the peak flux distributions for triggered vs. all long GRBs
    plt.figure()
    counts_all_long, bin_edges, _ = plt.hist(np.log10(long_fluxes), bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    counts_triggered_long, bin_edges, _ = plt.hist(np.log10(long_fluxes[trigger_index_long]), bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    plt.ylabel("Number of GRBs")
    plt.title("Peak flux distribution of simulated long GRBs")
    plt.legend()    
    plt.grid(True, which="both", alpha=0.3)     
    plt.tight_layout()
    # plt.savefig("BAM_PeakFlux_Distribution_Long.png", dpi=300, bbox_inches="tight")

    # Histogram of the peak flux distributions for triggered vs. all short GRBs
    plt.figure()
    counts_all_short, bin_edges, _ = plt.hist(np.log10(short_fluxes), bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    counts_triggered_short, bin_edges, _ = plt.hist(np.log10(short_fluxes[trigger_index_short]), bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    plt.ylabel("Number of GRBs")
    plt.title("Peak flux distribution of simulated short GRBs")
    plt.legend()    
    plt.grid(True, which="both", alpha=0.3)     
    plt.tight_layout()
    # plt.savefig("BAM_PeakFlux_Distribution_Short.png", dpi=300, bbox_inches="tight")

    # Detection Efficiency vs. peak flux for long GRBs
    bin_edges = bin_edges[:-1]  # Remove the last edge to match the counts length
    plt.figure()
    plt.step(10**bin_edges, counts_triggered_long / counts_all_long, where="post", color="tab:blue", linewidth=1.5, label="Long GRBs (%s ms) " % (int(t_long*1000)))
    plt.step(10**bin_edges, counts_triggered_short / counts_all_short, where="post", color="tab:red", linewidth=1.5, label="Short GRBs (%s ms)" % (int(t_short*1000)))
    plt.xlabel("Peak flux (ph cm$^{-2}$ s$^{-1}$) - 50-300 keV ")
    plt.ylabel("GRB Detection efficiency")
    plt.xscale('log')
    plt.legend()  
    plt.xlim(0.1, 25)
    plt.grid(True, which="both", alpha=0.3)          
    # plt.show()

    # bin_edges = bin_edges[:-1]  # Remove the last edge to match the counts length
    # plt.figure()
    # plt.step(bin_edges, counts_triggered_long / counts_all_long, where="post", color="tab:blue", linewidth=1.5, label="Long GRBs (%s ms) " % (int(t_long*1000)))
    # plt.step(bin_edges, counts_triggered_short / counts_all_short, where="post", color="tab:red", linewidth=1.5, label="Short GRBs (%s ms)" % (int(t_short*1000)))
    # plt.xlabel("Peak flux (ph cm$^{-2}$ s$^{-1}$) - 50-300 keV ")
    # plt.ylabel("GRB Detection efficiency")
    # # plt.xscale('log')
    # plt.legend()  
    # plt.xlim(np.log10(0.1), np.log10(2))
    # plt.grid(True, which="both", alpha=0.3)          
    # # plt.show()

    n = np.arange(len(long_fluxes[trigger_index_long]))
    N = np.cumsum(n[::-1])[::-1]  # Cumulative number of bursts above a given flux
    N = N / sum(N)  # Normalize to 1 for cumulative fraction    

    flux_long_sorted_reverse = np.sort(long_fluxes[trigger_index_long])
    plt.figure()
    plt.step(flux_long_sorted_reverse, N, label="Long GRBs", color='tab:blue', linewidth=1.5, alpha=0.75)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Peak flux (ph cm$^{-2}$ s$^{-1}$)")
    plt.ylabel("Cumulative number of bursts")
    plt.grid(True, alpha=0.3)
    # plt.show()

    # median_flux_long = np.median(flux_long_sorted_reverse)
    # crossing_index = np.argmin(np.abs(flux_long_sorted_reverse - median_flux_long))
    # normalization_factor = N[crossing_index]
    # print("Normalization factor for long GRBs:", normalization_factor)
    # P = np.arange(0.1, 2000.0, 0.01)
    # N = P**(-1.3) * normalization_factor  # Example slope of -1.5
    # plt.plot(P*median_flux_long, N, label="logN-logS slope = -1.2", color="gray", alpha=0.5,linestyle="--")

    n = np.arange(len(short_fluxes[trigger_index_short]))
    N = np.cumsum(n[::-1])[::-1]  # Cumulative number of bursts above a given flux
    N = N / sum(N)  # Normalize to 1 for cumulative fraction    

    flux_short_sorted_reverse = np.sort(short_fluxes[trigger_index_short])
    plt.step(flux_short_sorted_reverse, N, label="Short GRBs", color='tab:red', linewidth=1.5, alpha=0.75)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Peak flux (ph cm$^{-2}$ s$^{-1}$)")
    plt.ylabel("Cumulative number of bursts")
    plt.grid(True, alpha=0.3)

    # median_flux_short = np.median(flux_short_sorted_reverse)
    # crossing_index = np.argmin(np.abs(flux_short_sorted_reverse - median_flux_short))
    # normalization_factor = N[crossing_index]
    # print("Normalization factor for short GRBs:", normalization_factor)
    # P = np.arange(0.1, 2000.0, 0.01)
    # N = P**(-1.3) * normalization_factor  # Example slope of -1.5
    # plt.plot(P*median_flux_short, N, label="logN-logS slope = -1.2", color="gray", alpha=0.5,linestyle="--")

    # P = np.arange(0.1, 2000.0, 0.01)
    # N = P**(-1.4) * 1.75e7  # Example slope of -1.5
    # plt.plot(P, N, label="logN-logS slope = -1.2", color="gray", alpha=0.5,linestyle="--")

    # P = np.arange(0.1, 2000.0, 0.01)
    # N = P**(-1.3) * 1.0e6  # Example slope of -1.5
    # plt.plot(P, N, label="logN-logS slope = -1.2", color="gray", alpha=0.5,linestyle="--")

    plt.xlim(0.1, 1000.0)
    # plt.ylim(500,1e7)
    
    # Define the detection efficiency for long and short GRBs
    detection_efficiency_long = counts_triggered_long / counts_all_long
    detection_efficiency_short = counts_triggered_short / counts_all_short

    # 50% recovery fraction
    recovery_50_long = 10**bin_edges[np.where(detection_efficiency_long >= 0.5)[0][0]]
    recovery_50_short = 10**bin_edges[np.where(detection_efficiency_short >= 0.5)[0][0]]

    print(f"\n50% recovery fraction for long GRBs: {recovery_50_long:.3f} ph cm^-2 s^-1")
    print(f"50% recovery fraction for short GRBs: {recovery_50_short:.3f} ph cm^-2 s^-1")

    # 90% recovery fraction
    recovery_90_long = 10**bin_edges[np.where(detection_efficiency_long >= 0.1)[0][0]]
    recovery_90_short = 10**bin_edges[np.where(detection_efficiency_short >= 0.1)[0][0]]

    print(f"\n90% recovery fraction for long GRBs: {recovery_90_long:.3f} ph cm^-2 s^-1")
    print(f"90% recovery fraction for short GRBs: {recovery_90_short:.3f} ph cm^-2 s^-1")


    plt.show()


    # # Define the bins
    # bins = np.linspace(P_MIN, P_MAX, 500)

    # # Histogram of the peak flux distributions for triggered vs. all long GRBs
    # plt.figure()
    # counts_all_long, bin_edges, _ = plt.hist(long_fluxes, bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    # counts_triggered_long, bin_edges, _ = plt.hist(long_fluxes[trigger_index_long], bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    # plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    # plt.ylabel("Number of GRBs")
    # plt.title("Peak flux distribution of simulated long GRBs")
    # plt.legend()    
    # plt.grid(True, which="both", alpha=0.3)     
    # plt.tight_layout()
    # # plt.savefig("BAM_PeakFlux_Distribution_Long.png", dpi=300, bbox_inches="tight")

    # # Histogram of the peak flux distributions for triggered vs. all short GRBs
    # plt.figure()
    # counts_all_short, bin_edges, _ = plt.hist(short_fluxes, bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    # counts_triggered_short, bin_edges, _ = plt.hist(short_fluxes[trigger_index_short], bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    # plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    # plt.ylabel("Number of GRBs")
    # plt.title("Peak flux distribution of simulated short GRBs")
    # plt.legend()    
    # plt.grid(True, which="both", alpha=0.3)     
    # plt.tight_layout()
    # # plt.savefig("BAM_PeakFlux_Distribution_Short.png", dpi=300, bbox_inches="tight")

    # # Detection Efficiency vs. peak flux for long GRBs
    # bin_edges = bin_edges[:-1]  # Remove the last edge to match the counts length
    # plt.figure()
    # plt.step(bin_edges, counts_triggered_long / counts_all_long, where="post", color="tab:blue", linewidth=1.5, label="Long GRBs (%s ms) " % (int(T_LONG*1000)))
    # plt.step(bin_edges, counts_triggered_short / counts_all_short, where="post", color="tab:red", linewidth=1.5, label="Short GRBs (%s ms)" % (int(T_SHORT*1000)))
    # plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$) - 50-300 keV ")
    # plt.ylabel("GRB Detection efficiency")
    # plt.xscale('log')
    # plt.legend()  
    # plt.xlim(-0.5, 1)
    # plt.grid(True, which="both", alpha=0.3)          
    # # plt.show()

    plt.show()

    return

def main_likelihood(N=None, trigger_threshold=25, det='bam'):

    if det == 'bam6' or det == 'bam4':
        DET_AREA = DET_AREA_BAM
        BG_FLUX = BG_FLUX_BAM
    if det == 'gbm':
        DET_AREA = DET_AREA_GBM
        BG_FLUX = BG_FLUX_GBM

    print("\nCurrent Configuration:")
    print(f"  { 'BAM' if det == 'bam' else 'GBM' } effective area = {DET_AREA} cm^2")
    print(f"  Background flux @ L2 = {BG_FLUX} counts cm^-2 s^-1")
    print(f"  Systematic localization floor = {SIGMA_SYS_DEG} deg")
    print(f"  Trigger integration LGRBs = {T_LONG} s")
    print(f"  Trigger integration SGRBs = {T_SHORT} s")

    if det == 'bam':
        vectors = get_vectors_bam6()
    elif det == 'gbm':
        vectors = get_vectors_gbm()
    else:
        raise ValueError("Invalid detector type. Choose 'bam' or 'gbm'.")
        
    if N is None:
        N = N_SIM_LONG
        N = N_SIM_SHORT

    fig, axes = plt.subplots(1, len(SLOPES), figsize=(13, 5.5), sharey=True)

    if len(SLOPES) == 1:
        axes = [axes]

    for ax, slope in zip(axes, SLOPES):

        print(f"\nSimulating populations with logN-S slope = {slope:.1f}...")

        # Get the peak fluxes for the long and short GRB populations using the same logN-S sampler as before
        long_fluxes_sample = sample_peak_flux(N, slope=slope)
        short_fluxes_sample = sample_peak_flux(N, slope=slope)

        print("\nLocalizing long GRBs with likelihood method...")
        long50, long90, long_fluxes, long_ts = localize_population_likelihood(long_fluxes_sample, T_LONG, vectors, trigger_threshold=trigger_threshold)

        print("\nLocalizing short GRBs with likelihood method...")
        short50, short90, short_fluxes, short_ts = localize_population_likelihood(short_fluxes_sample, T_SHORT, vectors, trigger_threshold=trigger_threshold)

        trigger_index_long = np.where(long_ts >= trigger_threshold)[0]
        trigger_index_short = np.where(short_ts >= trigger_threshold)[0]

        long50_all = long50.copy()
        long50 = long50[trigger_index_long]
        long90_all = long90.copy()
        long90 = long90[trigger_index_long]

        short50_all = short50.copy()
        short50 = short50[trigger_index_short]
        short90_all = short90.copy()
        short90 = short90[trigger_index_short]

        print("\nPeak flux for all long GRBs = %.2f" % long_fluxes.mean())
        print("Peak flux for triggered long GRBs = %.2f" % long_fluxes[trigger_index_long].mean())
        print("\nPeak flux for all short GRBs = %.2f" % short_fluxes.mean())
        print("Peak flux for triggered short GRBs = %.2f" % short_fluxes[trigger_index_short].mean())

        print("\n\nAverage 90%% localization error (all long GRBs) = %.2f deg" % np.nanmean(long90_all))
        print("Average 90%% localization error (triggered long GRBs) = %.2f deg" % np.nanmean(long90))

        print("\nAverage 90%% localization error (all short GRBs) = %.2f deg" % np.nanmean(short90_all))
        print("Average 90%% localization error (triggered short GRBs) = %.2f deg" % np.nanmean(short90))

        print("\nLocalization fractions for key area thresholds:")
        print_fractions(f"Long GRBs, slope={slope:.1f}, 50%", long50)
        print_fractions(f"Long GRBs, slope={slope:.1f}, 90%", long90)
        print_fractions(f"Short GRBs, slope={slope:.1f}, 50%", short50)
        print_fractions(f"Short GRBs, slope={slope:.1f}, 90%", short90)


        for arr, label, color, ls in [
            (long50, "Long GRBs (50%)", "tab:blue", "-"),
            (long90, "Long GRBs (90%)", "tab:blue", "--"),
            (short50, "Short GRBs (50%)", "tab:red", "-"),
            (short90, "Short GRBs (90%)", "tab:red", "--"),
        ]:
            x, y = cdf(arr)
            ax.step(x, y, where="post", label=label, color=color, linestyle=ls, linewidth=2.3)

        ax.axvline(MOXI_FOV_AREA, color="green", linestyle=":", linewidth=2)
        ax.axvline(RASTER1_AREA, color="orange", linestyle=":", linewidth=2)
        ax.axvline(RASTER2_AREA, color="red", linestyle=":", linewidth=2)

        ax.axvspan(1, MOXI_FOV_AREA, color="green", alpha=0.05, label="Single MOXI pointing")
        ax.axvspan(MOXI_FOV_AREA, RASTER1_AREA, color="orange", alpha=0.04, label="One raster-equivalent")
        ax.axvspan(RASTER1_AREA, RASTER2_AREA, color="red", alpha=0.03, label="Extended raster")

        ax.set_xscale("log")
        ax.set_xlim(1, 1e5)
        ax.set_ylim(0, 1.05)
        ax.set_title(rf"logN-logS slope $s={slope:.1f}$")
        ax.set_xlabel("Localization confidence region (deg$^2$)")
        ax.grid(True, which="both", alpha=0.3)

    axes[0].set_ylabel("Cumulative fraction of localized GRBs")
    axes[0].legend(loc="lower right", fontsize=8)

    # plt.suptitle("Cumulative BAM localization-area distribution", fontsize=14)
    plt.tight_layout()
    # plt.savefig("BAM_Localization_CDF_LogNS_Likelihood.png", dpi=300, bbox_inches="tight")
    # print(f"\nSaved figure: BAM_Localization_CDF_LogNS_Likelihood.png")

    plt.show()


    # Define the bins
    bins = np.linspace(np.log10(P_MIN), np.log10(P_MAX), 200)

    # Histogram of the peak flux distributions for triggered vs. all long GRBs
    counts_all_long, bin_edges, _ = plt.hist(np.log10(long_fluxes), bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    counts_triggered_long, bin_edges, _ = plt.hist(np.log10(long_fluxes[trigger_index_long]), bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    plt.ylabel("Number of GRBs")
    plt.title("Peak flux distribution of simulated long GRBs")
    plt.legend()    
    plt.grid(True, which="both", alpha=0.3)     
    plt.tight_layout()
    # plt.savefig("BAM_PeakFlux_Distribution_Likelihood_Long.png",
    #             dpi=300, bbox_inches="tight")
    plt.show()

    # Histogram of the peak flux distributions for triggered vs. all short GRBs
    counts_all_short, bin_edges, _ = plt.hist(np.log10(short_fluxes), bins=bins, alpha=1, label="All GRBs", color="tab:blue")
    counts_triggered_short, bin_edges, _ = plt.hist(np.log10(short_fluxes[trigger_index_short]), bins=bins, alpha=0.75, label="Triggered GRBs", color="tab:red")
    plt.xlabel("log10 Peak flux (ph cm$^{-2}$ s$^{-1}$)")  
    plt.ylabel("Number of GRBs")
    plt.title("Peak flux distribution of simulated short GRBs")
    plt.legend()    
    plt.grid(True, which="both", alpha=0.3)     
    plt.tight_layout()
    # plt.savefig("BAM_PeakFlux_Distribution_Likelihood_Short.png",
    #             dpi=300, bbox_inches="tight")
    plt.show()

    # Detection Efficiency vs. peak flux for long GRBs
    bin_edges = bin_edges[:-1]  # Remove the last edge to match the counts length
    plt.step(bin_edges, counts_triggered_long / counts_all_long, where="post", color="tab:blue", linewidth=1.5, label="Long GRBs (1024 ms)")
    plt.step(bin_edges, counts_triggered_short / counts_all_short, where="post", color="tab:orange", linewidth=1.5, label="Short GRBs (64 ms)")
    plt.xlabel("50-300 keV Peak flux (ph cm$^{-2}$ s$^{-1}$)")
    plt.ylabel("GRB Detection efficiency")
    plt.xscale('log')
    plt.legend()  
    plt.xlim(0.03, 3)
    plt.grid(True, which="both", alpha=0.3)          
    plt.show() 



if __name__ == "__main__":
    main()
