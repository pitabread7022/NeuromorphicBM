import torch
import torch.nn as nn
import time
from collections import deque

class BioComponent(nn.Module):
    """Base class providing latency monitoring."""
    def __init__(self):
        super().__init__()
        self.latency_ms = 0.0

    def monitor(func):
        def wrapper(self, *args, **kwargs):
            start = time.perf_counter()
            result = func(self, *args, **kwargs)
            self.latency_ms = (time.perf_counter() - start) * 1000
            return result
        return wrapper

# --- Standard LIF soma (with latency monitor) ---
class ModelSoma(BioComponent):
    """Leaky‑Integrate‑and‑Fire neuron with refractory period."""
    def __init__(self, v_rest=-70.0, v_thresh=-50.0, v_reset=-75.0, tau_m=20.0, t_ref=5.0):
        super().__init__()
        self.v_rest, self.v_thresh, self.v_reset = v_rest, v_thresh, v_reset
        self.tau_m, self.t_ref = tau_m, t_ref
        self.register_buffer('v', torch.tensor(v_rest))
        self.register_buffer('last_spike_time', torch.tensor(-1e9))

    @BioComponent.monitor
    def forward(self, current_input, current_time, dt):
        if current_time - self.last_spike_time < self.t_ref:
            self.v.fill_(self.v_reset)
            return 0.0
        dv = (-(self.v - self.v_rest) + current_input) * (dt / self.tau_m)
        self.v += dv
        if self.v >= self.v_thresh:
            self.v.fill_(self.v_reset)
            self.last_spike_time.fill_(current_time)
            return 1.0
        return 0.0

# --- Optional axonal delay component ---
class ModelAxon(BioComponent):
    """Implements a FIFO queue to model transmission delay."""
    def __init__(self, delay_ms, dt):
        super().__init__()
        self.delay_steps = int(delay_ms / dt)
        self.queue = deque([0.0] * self.delay_steps, maxlen=self.delay_steps + 1)

    @BioComponent.monitor
    def forward(self, spike):
        self.queue.append(spike)
        return self.queue.popleft()

class CriticalDendriticTree(BioComponent):
    """Handles reception, STDP, homeostatic scaling, and structural pruning.
    Supports excitatory (default) and inhibitory neurons via `is_inhibitory` flag.
    """
    def __init__(self, input_dim, is_inhibitory=False):
        super().__init__()
        self.is_inhibitory = is_inhibitory
        initial_val = -10.0 if is_inhibitory else 15.0
        self.weights = nn.Parameter(torch.full((input_dim,), initial_val) + torch.randn(input_dim) * 2.0)
        self.register_buffer('pre_trace', torch.zeros(input_dim))
        self.tau_stdp = 20.0
        self.target_firing_rate = 0.2  # target 20% activity
        self.homeostatic_coeff = 0.05  # stronger scaling

    def forward(self, x, dt):
        # Temporal trace update
        self.pre_trace = self.pre_trace * torch.exp(torch.tensor(-dt / self.tau_stdp)) + x
        # Signal reception
        return torch.sum(x * self.weights)

    def apply_plasticity(self, post_spike, network_activity_avg):
        # STDP
        if post_spike > 0:
            delta = 0.1 if not self.is_inhibitory else -0.05
            self.weights.data += delta * self.pre_trace
        # Homeostatic scaling
        scaling = self.target_firing_rate / (network_activity_avg + 1e-6)
        self.weights.data *= (1.0 + self.homeostatic_coeff * (scaling - 1.0))
        # Structural pruning
        self.weights.data[torch.abs(self.weights.data) < self.prune_threshold] = 0.0

# --- Standard LIF soma (with latency monitor) ---
class ModelSoma(BioComponent):
    """Leaky‑Integrate‑and‑Fire neuron with refractory period."""
    def __init__(self, v_rest=-70.0, v_thresh=-50.0, v_reset=-75.0, tau_m=20.0, t_ref=5.0):
        super().__init__()
        self.v_rest, self.v_thresh, self.v_reset = v_rest, v_thresh, v_reset
        self.tau_m, self.t_ref = tau_m, t_ref
        self.register_buffer('v', torch.tensor(v_rest))
        self.register_buffer('last_spike_time', torch.tensor(-1e9))

    @BioComponent.monitor
    def forward(self, current_input, current_time, dt):
        if current_time - self.last_spike_time < self.t_ref:
            self.v.fill_(self.v_reset)
            return 0.0
        dv = (-(self.v - self.v_rest) + current_input) * (dt / self.tau_m)
        self.v += dv
        if self.v >= self.v_thresh:
            self.v.fill_(self.v_reset)
            self.last_spike_time.fill_(current_time)
            return 1.0
        return 0.0

# --- Optional axonal delay component ---
class ModelAxon(BioComponent):
    """Implements a FIFO queue to model transmission delay."""
    def __init__(self, delay_ms, dt):
        super().__init__()
        self.delay_steps = int(delay_ms / dt)
        self.queue = deque([0.0] * self.delay_steps, maxlen=self.delay_steps + 1)

    @BioComponent.monitor
    def forward(self, spike):
        self.queue.append(spike)
        return self.queue.popleft()



class UnifiedNeuron(nn.Module):
    """A neuron that combines the critical dendrite (STDP + homeostatic scaling) with
    the standard LIF soma and optional axonal delay.

    Parameters
    ----------
    neuron_id: int
        Identifier for the neuron (used for debugging).
    input_dim: int
        Number of incoming connections (size of input vector).
    dt: float
        Simulation timestep.
    use_axon_delay: bool
        Whether to include the Axon delay component.
    """
    def __init__(self, neuron_id: int, input_dim: int, dt: float = 1.0, use_axon_delay: bool = True,
                 target_firing_rate: float = 0.2, homeostatic_coeff: float = 0.2, prune_threshold: float = 0.05):
        super().__init__()
        self.neuron_id = neuron_id
        self.dt = dt
        self.use_axon_delay = use_axon_delay
        # Critical dendrite includes STDP, homeostatic scaling, structural pruning, and handles inhibitory flags internally.
        self.dendrite = CriticalDendriticTree(input_dim)
        # Set scaling parameters on dendrite
        self.dendrite.target_firing_rate = target_firing_rate
        self.dendrite.homeostatic_coeff = homeostatic_coeff
        self.dendrite.prune_threshold = prune_threshold
        # Standard LIF soma with latency monitoring.
        self.soma = ModelSoma()
        # Optional axon delay.
        if self.use_axon_delay:
            self.axon = ModelAxon(delay_ms=2.0, dt=dt)
        else:
            self.axon = None
        # Latency placeholder – will be filled by component monitors.
        self.latency_ms = 0.0

    def forward(self, x: torch.Tensor, current_time: float, network_avg_activity: float):
        """Run one simulation step.

        Parameters
        ----------
        x: torch.Tensor
            Input current for this neuron (shape: [input_dim]).
        current_time: float
            Global simulation time.
        network_avg_activity: float
            Average firing rate of the previous timestep – used by homeostatic scaling.
        """
        # Dendritic processing (includes STDP and homeostatic scaling inside).
        synaptic_sum = self.dendrite(x, self.dt)
        # Soma integration and spike generation.
        spike = self.soma(synaptic_sum, current_time, self.dt)
        # Apply dendritic plasticity based on the produced spike.
        # CriticalDendriticTree expects the network average activity for homeostatic scaling.
        self.dendrite.apply_plasticity(spike, network_avg_activity)
        # Axonal delay (optional).
        if self.axon is not None:
            out_spike = self.axon(spike)
        else:
            out_spike = spike
        return out_spike

    def get_total_latency(self) -> float:
        """Sum latencies of constituent components."""
        total = 0.0
        total += getattr(self.dendrite, "latency_ms", 0.0)
        total += getattr(self.soma, "latency_ms", 0.0)
        if self.axon is not None:
            total += getattr(self.axon, "latency_ms", 0.0)
        return total
