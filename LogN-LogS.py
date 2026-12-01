import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv(
    "/Users/dkocevsk/Research/Missions/XTRA/Instrument/BAM/Analysis/Localizations/T90vsPeakFlux.txt",
    sep=r"\s+",
    comment="#",
    names=["t90", "flux"],
)

t90 = df["t90"].to_numpy().astype(str)
flux = df["flux"].to_numpy().astype(float)

short_index = np.where(t90 <= 2)
long_index = np.where(t90 > 2)

# Sort flux from high to low and compute cumulative count N(>S)
flux_short_sorted = np.sort(flux[short_index])[::-1]
cum_n_short = np.arange(1, len(flux_short_sorted) + 1)
logS_short = np.log10(flux_short_sorted)
logN_short = np.log10(cum_n_short)

flux_long_sorted = np.sort(flux[long_index])[::-1]
cum_n_long = np.arange(1, len(flux_long_sorted) + 1)
logS_long = np.log10(flux_long_sorted)
logN_long = np.log10(cum_n_long)

plt.figure(figsize=(6, 4))
plt.step(logS_short, logN_short, color="tab:blue", label="Short")
plt.step(logS_long, logN_long, color="tab:orange", label="Long")
plt.xlabel("log S")
plt.ylabel("log N")
plt.title("Cumulative logN-logS")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

