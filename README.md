# BCa Coverage Simulation

This project contains a hierarchical (issue + trial) BCa bootstrap confidence interval simulation, designed to test coverage on skewed and heavy-tailed degradation data.

## Project Structure
- `BCaSimulation.py`: The main simulation script.
- `PlotActualDistributions.py`: A utility script to plot the exact configured distributions.
- `config.json`: Configuration file containing all simulation parameters.

## Usage

### 1. Basic Run
To run the simulation with default parameters or the parameters defined in `config.json`:
```bash
python BCaSimulation.py --config config.json
```

### 2. Custom Output Name
You can override the output directory prefix using the `--output_name` argument:
```bash
python BCaSimulation.py --config config.json --output_name experiment_A
```

### 3. Modifying Parameters
Edit `config.json` to change:
- `N_STUDIES`: Number of simulated evaluations (default 5000).
- `N_BOOT`: Bootstrap replications (default 20,000).
- `OUTPUT_BASE_DIR`: Where the results will be saved.
- `ZERO_FRACTION`, `IMPROVE_FRACTION`, etc.: To change the underlying population distribution.

## Outputs
Each run creates a new timestamped folder in your `OUTPUT_BASE_DIR` containing:
- `run_report.txt`: Summary of configuration, population metrics, and empirical coverage results.
- `simulated_distributions.png`: KDE plot of the baseline and degradation distributions from the simulation.
- `actual_configured_distributions.png`: Exact PDF plots of the configured mixture models.
