"""Run PyBNF fits in parallel over every .conf file in the conf_files directory.

Discovers all *.conf files under CONF_DIR and launches `pybnf -c <file> -o` for
each one across a pool of worker processes (leaving one CPU core free).
"""
import subprocess
import os
import sys
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import CONF_DIR


# Function to run the command for a single file
def run_job(file_path):
    command = f"pybnf -c {file_path} -o"
    try:
        subprocess.run(command, shell=True, check=True)
        print(f"Job completed for {file_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error running job for {file_path}: {e}")

def main(directory):
    # Get list of .conf files in the specified directory
    files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.conf')]

    # Determine the number of cores to use (leaving one core free)
    num_cores = max(cpu_count() - 1, 1)

    # Create a pool of worker processes
    with Pool(processes=num_cores) as pool:
        pool.map(run_job, files)

if __name__ == "__main__":
    # Set the directory containing the .conf files
    conf_directory = CONF_DIR
    main(conf_directory)
