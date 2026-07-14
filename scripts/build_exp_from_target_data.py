#!/usr/bin/env python3
"""
Build the per-jurisdiction .exp fitting targets from the FluSight hub's final
target-hospital-admissions.csv (bundled in data/).

Week 0 is anchored to MMWR epiweek 26/2025 (week ending 2025-06-28), matching the
season index used throughout this project, and the series runs to season end
(2026-05-30). Writes <exp_files>/<State>_flu.exp plus USA_flu.exp (real hub US value).
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PROJECT_ROOT, EXP_DIR, DATA_DIR

WEEK0 = pd.Timestamp("2025-06-28")   # epiweek 26/2025 week-ending Saturday
END   = pd.Timestamp("2026-05-30")   # season last target date

def main():
    src = os.path.join(DATA_DIR, "target-hospital-admissions.csv")
    hub = pd.read_csv(src, dtype={"location": str})
    hub["date"] = pd.to_datetime(hub["date"])
    loc = pd.read_csv(os.path.join(DATA_DIR, "locations.csv"), dtype={"location": str})
    os.makedirs(EXP_DIR, exist_ok=True)

    def write_series(fips, out_name):
        s = hub[hub.location == fips].sort_values("date")
        s = s[(s.date >= WEEK0) & (s.date <= END)]
        vals = s.value.to_numpy(dtype=float)
        df = pd.DataFrame({"#time": np.arange(len(vals), dtype=int), "H_weekly": vals})
        df.to_csv(os.path.join(EXP_DIR, out_name), sep="\t", index=False)
        return len(vals)

    n = 0
    for row in loc.itertuples():
        if row.location == "US":
            write_series("US", "USA_flu.exp")
        else:
            write_series(row.location, f"{row.location_name.replace(' ', '_')}_flu.exp")
            n += 1
    print(f"wrote {n} state .exp files + USA_flu.exp to {EXP_DIR}")

if __name__ == "__main__":
    main()
