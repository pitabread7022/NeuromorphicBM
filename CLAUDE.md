# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Development Commands

- **Install dependencies** (using UV, the tool specified in `pyproject.toml`):
  ```bash
  uv sync               # create a virtual environment and install all deps
  ```
  The command sets up a venv in `.venv` and respects the custom PyTorch index.

- **Run the main simulation**:
  ```bash
  python main.py
  ```
  Produces `neural_dynamics.png` showing membrane potentials, spike raster, and latency monitor.

- **Run the criticality demo** (visualizes avalanches and scale‑free behaviour):
  ```bash
  python src/critical_visual.py
  ```

- **Build a distribution** (if you need a wheel or source archive):
  ```bash
  uv build
  ```
  The resulting files appear in `dist/`.

- **Run lint / type checks** (project uses standard tools; replace with your preferred linter):
  ```bash
  uv run flake8 .   # example; install flake8 if needed
  ```

- **Run a single test** – the repository currently has no test suite; you may add tests using `pytest` and run them with:
  ```bash
  uv run pytest path/to/test_file.py
  ```

## High‑Level Architecture

- **`main.py`** defines `BioNetwork`, a recurrent network of `CompleteNeuron` instances (`src/model.py`). Each neuron consists of:
  - **DendriticTree** – receives inputs, applies STDP‑style plasticity and structural pruning.
  - **Soma** – leaky‑integrate‑and‑fire unit with refractory period.
  - **Axon** – models transmission delay via a FIFO queue.
  - The network steps through time, updates weights, records voltage, spikes, and latency for visualisation.

- **`src/critical_neuron.py`** provides an alternative neuron model geared toward self‑organized criticality:
  - Supports excitatory/inhibitory polarity, homeostatic scaling, and avalanches.
  - `CriticalNetwork` builds a mixed E/I population (80 % excitatory, 20 % inhibitory) with random recurrent connectivity.
  - During each step it aggregates network activity, applies plasticity, and tracks avalanche sizes for analysis.

- **Visualization scripts**:
  - `main.py` visualises membrane potentials, spike rasters, and a latency monitor.
  - `src/critical_visual.py` visualises spike rasters coloured by neuron type, voltage heatmaps, and log‑log avalanche size distributions with a reference power‑law.

- **Data flow**:
  1. External inputs (or random kicks) are injected each step.
  2. Each neuron computes a synaptic sum → soma integration → spike generation.
  3. Plasticity rules update dendritic weights based on spike timing and network‑wide activity.
  4. Axonal delay queues propagate spikes to the next time step.
  5. The network records per‑step state for downstream plotting.

- **Key concepts**:
  - **STDP** (Spike‑Timing‑Dependent Plasticity) in `DendriticTree.update_plasticity` / `apply_plasticity`.
  - **Structural pruning** removes weak connections.
  - **Homeostatic scaling** keeps firing rates near a target (critical network).
  - **Avalanche tracking** captures scale‑free cascades characteristic of critical systems.

## Project Structure (summary)
```
.
├─ main.py                # Standard BioNetwork demo
├─ src/
│   ├─ model.py          # Generic neuron components (DendriticTree, Soma, Axon, CompleteNeuron)
│   ├─ critical_neuron.py# Criticality‑focused neuron and network
│   └─ critical_visual.py# Visualisation for critical network
├─ pyproject.toml        # Dependencies (UV, torch, numpy, matplotlib)
├─ uv.lock               # UV lockfile
└─ neural_dynamics.png   # Output of the main demo
```

Use the commands above to install, run, and explore the simulations.
