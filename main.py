"""Legacy entry point — delegates to run_experiment.py."""
import runpy

if __name__ == "__main__":
    print("Note: main.py is deprecated. Use: .venv/bin/python run_experiment.py --task multiclass --mode TS+C1")
    runpy.run_module("run_experiment", run_name="__main__")
