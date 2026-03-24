# Synaptic Neuromorph

This repository provides a unified neuromorphic simulation that combines:

- **Critical dynamics** (excitatory/inhibitory balance, homeostatic scaling, STDP, structural pruning)
- **Standard LIF neuron behavior** with optional axonal transmission delay
- **Latency monitoring** for each component
- **Combined visualisation** (voltage heatmap, spike raster, latency monitor, avalanche size distribution)

## Quick start

```bash
# Install dependencies (requires UV)
uv sync

# Run the unified simulation (default: 25 neurons, 500 steps)
python run_unified.py
```

### Command‑line options

- `--neurons N` – number of neurons (default = 25)
- `--steps S` – simulation steps (default = 500)
- `--dt D` – timestep in ms (default = 1.0)
- `--exc_inhib_ratio R` – proportion of excitatory neurons (default = 0.8)
- `--axon_delay true|false` – enable/disable axonal delay (default = true)

The script will produce `unified_dynamics.png` showing all four plots.
