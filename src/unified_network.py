import torch
import torch.nn as nn
import numpy as np
import time
from src.unified_neuron import UnifiedNeuron

class UnifiedNetwork(nn.Module):
    """Network that combines excitatory/inhibitory balance, critical plasticity, and optional axonal delay.

    Parameters
    ----------
    num_neurons: int
        Total number of neurons in the network.
    dt: float, default 1.0
        Simulation timestep.
    exc_inhib_ratio: float, default 0.8
        Proportion of excitatory neurons (0.0‑1.0). The remainder are inhibitory.
    use_axon_delay: bool, default True
        Whether each neuron includes an axonal delay component.
    """
    def __init__(self, num_neurons: int = 25, dt: float = 1.0, exc_inhib_ratio: float = 0.8, use_axon_delay: bool = True,
                 target_firing_rate: float = 0.2, homeostatic_coeff: float = 0.2, prune_threshold: float = 0.05):
        super().__init__()
        self.num_neurons = num_neurons
        self.dt = dt
        self.current_time = 0.0
        self.use_axon_delay = use_axon_delay
        # Determine excitatory vs inhibitory flags.
        self.is_inhibitory = [True if i % int(1 / (1 - exc_inhib_ratio)) == 0 else False for i in range(num_neurons)]
        # Create neurons.
        self.neurons = nn.ModuleList([
            UnifiedNeuron(i, num_neurons, dt=dt, use_axon_delay=self.use_axon_delay,
                          target_firing_rate=target_firing_rate, homeostatic_coeff=homeostatic_coeff, prune_threshold=prune_threshold)
            for i in range(num_neurons)
        ])
        # Random recurrent connectivity (binary mask).
        self.adj = (torch.rand(num_neurons, num_neurons) > 0.6).float()
        # History containers.
        self.history = {
            'v': [],            # membrane potentials per neuron per step
            'spikes': [],       # spike vectors per step
            'latencies': [],    # total latency per step (ms)
            'avalanche_sizes': []
        }

    def step(self, ext_in: torch.Tensor):
        """Advance the network by one timestep.

        Parameters
        ----------
        ext_in: torch.Tensor
            External input current vector (size = num_neurons).
        """
        # Previous spikes (or zeros on first step).
        prev_spikes = torch.tensor(self.history['spikes'][-1]) if self.history['spikes'] else torch.zeros(self.num_neurons)
        # Global average activity used for homeostatic scaling.
        avg_act = prev_spikes.mean()
        current_spikes = torch.zeros(self.num_neurons)
        total_latency = 0.0
        for i, neuron in enumerate(self.neurons):
            # Recurrent input from the network + external drive + small noise.
            net_input = torch.sum(prev_spikes * self.adj[i]) + ext_in[i] + (torch.randn(1) * 0.2)
            spike = neuron(net_input, self.current_time, avg_act)
            current_spikes[i] = spike
            total_latency += neuron.get_total_latency()
        # Record history.
        self.history['spikes'].append(current_spikes.tolist())
        self.history['v'].append([n.soma.v.item() for n in self.neurons])
        self.history['latencies'].append(total_latency)
        # Avalanche tracking – count spikes when any occur.
        num_spikes = current_spikes.sum().item()
        if num_spikes > 0:
            self.history['avalanche_sizes'].append(num_spikes)
        # Increment global time.
        self.current_time += self.dt
        return current_spikes
