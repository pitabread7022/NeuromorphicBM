import torch
import torch.nn as nn
import time

class CriticalDendriticTree(nn.Module):
    """Dendritic tree with STDP, homeostatic scaling, and structural pruning.
    Parameters
    ----------
    input_dim: int
        Dimensionality of the input vector.
    is_inhibitory: bool, default False
        Whether this neuron is inhibitory (negative base weights).
    target_firing_rate: float, default 0.2
        Desired average activity (20% of neurons firing per step).
    homeostatic_coeff: float, default 0.05
        Strength of the homeostatic scaling factor.
    """
    def __init__(self, input_dim: int, is_inhibitory: bool = False,
                 target_firing_rate: float = 0.2, homeostatic_coeff: float = 0.05):
        super().__init__()
        self.is_inhibitory = is_inhibitory
        init_val = -10.0 if is_inhibitory else 15.0
        self.weights = nn.Parameter(torch.full((input_dim,), init_val) + torch.randn(input_dim) * 2.0)
        self.register_buffer('pre_trace', torch.zeros(input_dim))
        self.tau_stdp = 20.0
        self.target_firing_rate = target_firing_rate
        self.homeostatic_coeff = homeostatic_coeff

    def forward(self, x: torch.Tensor, dt: float):
        # Update trace (leaky integrator)
        self.pre_trace = self.pre_trace * torch.exp(torch.tensor(-dt / self.tau_stdp)) + x
        # Return synaptic sum
        return torch.sum(x * self.weights)

    def apply_plasticity(self, post_spike: float, network_activity_avg: float):
        # STDP update
        if post_spike > 0:
            delta = 0.1 if not self.is_inhibitory else -0.05
            self.weights.data += delta * self.pre_trace
        # Homeostatic scaling (stronger effect)
        scaling = self.target_firing_rate / (network_activity_avg + 1e-6)
        self.weights.data *= (1.0 + self.homeostatic_coeff * (scaling - 1.0))
        # Structural pruning
        self.weights.data[torch.abs(self.weights.data) < 0.1] = 0.0
