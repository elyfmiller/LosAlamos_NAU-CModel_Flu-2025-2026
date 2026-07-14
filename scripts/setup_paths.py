#!/usr/bin/env python3
"""
One-time setup: fill the machine-specific paths into the PyBNF conf files.

Replaces the {{REPO_ROOT}} and {{BNG_COMMAND}} placeholders in conf_files/*.conf
(and templates/conf_template.conf) with this machine's values, taken from config.py
(override with the NAU_FLU_ROOT / BNG_COMMAND environment variables).

Run once after cloning:
    export BNG_COMMAND=/path/to/BioNetGen/BNG2.pl
    python scripts/setup_paths.py

The edited conf files then contain absolute local paths; leave those local edits
uncommitted so the repo stays portable.
"""
import os, sys, glob

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PROJECT_ROOT, BNG_COMMAND, CONF_DIR, TEMPLATE_DIR

def localize(path):
    t = open(path).read()
    t = t.replace("{{REPO_ROOT}}", PROJECT_ROOT).replace("{{BNG_COMMAND}}", BNG_COMMAND)
    open(path, "w").write(t)

def main():
    confs = sorted(glob.glob(os.path.join(CONF_DIR, "*.conf")))
    for c in confs:
        localize(c)
    tmpl = os.path.join(TEMPLATE_DIR, "conf_template.conf")
    if os.path.exists(tmpl):
        localize(tmpl)
    print(f"localized {len(confs)} conf files + template")
    print(f"  REPO_ROOT   = {PROJECT_ROOT}")
    print(f"  BNG_COMMAND = {BNG_COMMAND}")
    if not os.path.exists(BNG_COMMAND):
        print("  WARNING: BNG_COMMAND does not exist on this machine — set the BNG_COMMAND env var.")

if __name__ == "__main__":
    main()
