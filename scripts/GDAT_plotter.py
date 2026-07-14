"""Plot a model GDAT hospitalization trajectory against the experimental
(EXP) CDC weekly hospitalization data for a single state, and save the
comparison figure as a PNG.
"""
import pandas as pd
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PROJECT_ROOT, BNG_COMMAND, MODEL_DIR, CONF_DIR, EXP_DIR, RESULTS_DIR, DATA_DIR

# --- file paths ---
exp_file = os.path.join(EXP_DIR, "Alabama_flu.exp")
# EXAMPLE: point this at a real PyBNF model .gdat output for the state of interest
# (a specific fit run produces it under RESULTS_DIR). Edit to the .gdat you want to plot.
gdat_file = os.path.join(RESULTS_DIR, "Alabama", "Alabama_flu.gdat")

# --- load EXP data ---
with open(exp_file, "r") as f:
    header = f.readline().strip().lstrip("#").split()
exp = pd.read_csv(exp_file, delim_whitespace=True, comment="#", names=header)

# --- load GDAT data ---
with open(gdat_file, "r") as f:
    gheader = f.readline().strip().lstrip("#").split()
gdat = pd.read_csv(gdat_file, delim_whitespace=True, comment="#", names=gheader)

# --- align series (weeks) ---
weeks_exp = exp["time"]
h_exp = exp["H_weekly"]
weeks_mod = gdat["time"]
h_mod = gdat["H_obs"]


# --- plot ---
plt.figure(figsize=(8,5))
plt.scatter(weeks_exp, h_exp, marker="+", label="EXP data (CDC weekly)", color="red")
plt.plot(weeks_mod, h_mod, "-", label="Model (H_obs)", color="black")

plt.xlabel("Week")
plt.ylabel("Weekly hospitalizations")
plt.title("New Model Check (Alabama)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "DE_checks", "alabama_DE.png"), dpi=500)
