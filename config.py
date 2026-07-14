"""
Central path/configuration for the LosAlamos_NAU-CModel_Flu 2025-2026 pipeline.

Nothing here is machine-specific by default: PROJECT_ROOT resolves to this repo,
and every script derives its paths from it. Override on a given machine with
environment variables (recommended) or by editing the two defaults below.

    export NAU_FLU_ROOT=/path/to/this/repo         # usually auto-detected
    export BNG_COMMAND=/path/to/BioNetGen/BNG2.pl  # required to run PyBNF fits
"""
import os

# Repo root (directory containing this file) unless overridden.
PROJECT_ROOT = os.environ.get(
    "NAU_FLU_ROOT", os.path.dirname(os.path.abspath(__file__))
)

# Path to BioNetGen's BNG2.pl (needed only when running PyBNF fits).
BNG_COMMAND = os.environ.get(
    "BNG_COMMAND",
    "/opt/anaconda3/lib/python3.12/site-packages/bionetgen/bng-mac/BNG2.pl",
)

# Standard subdirectories.
MODEL_DIR       = os.path.join(PROJECT_ROOT, "model_files")
CONF_DIR        = os.path.join(PROJECT_ROOT, "conf_files")
EXP_DIR         = os.path.join(PROJECT_ROOT, "exp_files")
RESULTS_DIR     = os.path.join(PROJECT_ROOT, "results")
DATA_DIR        = os.path.join(PROJECT_ROOT, "data")
SUBMISSIONS_DIR = os.path.join(PROJECT_ROOT, "submissions")
TEMPLATE_DIR    = os.path.join(PROJECT_ROOT, "templates")
