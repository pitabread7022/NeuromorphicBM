import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from src.unified_network import UnifiedNetwork
from src.logger_util import get_logger

def visualize_unified(network, steps):
    v_hist = np.array(network.history['v']).T  # shape: (num_neurons, steps)
    s_hist = np.array(network.history['spikes']).T
    latencies = np.array(network.history['latencies'])
    avalanche_sizes = np.array(network.history['avalanche_sizes'])

    fig, axs = plt.subplots(4, 1, figsize=(12, 14), gridspec_kw={'height_ratios': [3, 2, 1, 2]})

    # 1. Voltage heatmap
    im = axs[0].imshow(v_hist, aspect='auto', cmap='magma', origin='lower')
    axs[0].set_title('Neural Population Voltage (Soma Integration)')
    axs[0].set_ylabel('Neuron ID')
    fig.colorbar(im, ax=axs[0], label='Voltage (mV)')

    # 2. Spike raster (colour by inhibitory/excitatory)
    for i in range(network.num_neurons):
        spike_times = np.where(s_hist[i] > 0)[0]
        color = 'red' if network.is_inhibitory[i] else 'black'
        axs[1].scatter(spike_times, [i] * len(spike_times), marker='|', color=color, s=50)
    axs[1].set_title('Spike Raster (Red = Inhibitory, Black = Excitatory)')
    axs[1].set_ylabel('Neuron ID')

    # 3. Latency monitor
    axs[2].fill_between(range(steps), latencies, color='orange', alpha=0.4, label='CPU Latency (ms)')
    axs[2].axhline(y=network.dt, color='black', linestyle='--', label='Biological dt')
    axs[2].set_title('Latency Monitor')
    axs[2].set_ylabel('Latency (ms)')
    axs[2].legend()

    # 4. Avalanche size distribution (log‑log)
    if avalanche_sizes.size > 0:
        counts = np.bincount(avalanche_sizes.astype(int))
        sizes = np.arange(len(counts))
        mask = counts > 0
        axs[3].loglog(sizes[mask], counts[mask], 'o-', label='Avalanche Data')
        # Reference power‑law with slope -1.5
        ref = counts[mask][0] * (sizes[mask] / sizes[mask][0]) ** -1.5
        axs[3].loglog(sizes[mask], ref, '--', label='Power‑law (‑1.5)')
        axs[3].set_title('Avalanche Size Distribution')
        axs[3].set_xlabel('Avalanche Size (spikes)')
        axs[3].set_ylabel('Count')
        axs[3].legend()
    else:
        axs[3].text(0.5, 0.5, 'No avalanches recorded', ha='center')
        axs[3].set_title('Avalanche Size Distribution')
        axs[3].set_xlabel('Avalanche Size (spikes)')
        axs[3].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig('unified_dynamics.png')
    # plt.show()


def main():
    parser = argparse.ArgumentParser(description='Run unified neuromorphic simulation')
    parser.add_argument('--neurons', type=int, default=25, help='Number of neurons')
    parser.add_argument('--steps', type=int, default=500, help='Simulation steps')
    parser.add_argument('--dt', type=float, default=1.0, help='Time step')
    parser.add_argument('--exc_inhib_ratio', type=float, default=0.83, help='Excitatory proportion (0‑1)')
    parser.add_argument('--axon_delay', type=str, default='true', help='Enable axonal delay (true/false)')
    parser.add_argument('--target_firing_rate', type=float, default=0.2, help='Desired average firing rate (fraction of neurons)')
    parser.add_argument('--homeostatic_coeff', type=float, default=0.2, help='Strength of homeostatic scaling')
    parser.add_argument('--prune_threshold', type=float, default=0.05, help='Weight pruning threshold')
    args = parser.parse_args()
    use_axon = args.axon_delay.lower() == 'true'
    net = UnifiedNetwork(num_neurons=args.neurons, dt=args.dt, exc_inhib_ratio=args.exc_inhib_ratio,
                        use_axon_delay=use_axon, target_firing_rate=args.target_firing_rate,
                        homeostatic_coeff=args.homeostatic_coeff, prune_threshold=args.prune_threshold)
    # Set up logger
    logger = get_logger()
    logger.info({"event": "simulation_start", "neurons": args.neurons, "steps": args.steps, "dt": args.dt, "exc_inhib_ratio": args.exc_inhib_ratio, "axon_delay": use_axon})
    for t in range(args.steps):
        ext_in = torch.zeros(args.neurons)
        # Pulse patterns similar to both demos
        if t % 15 == 0:
            ext_in[0] = 1.5
        if t % 25 == 0:
            ext_in[5 % args.neurons] = 1.2
        if t % 50 == 0:
            idx = np.random.randint(0, args.neurons)
            ext_in[idx] = 40.0
        try:
            net.step(ext_in)
            # Gather step metrics
            total_latency = net.history['latencies'][-1]
            spikes = net.history['spikes'][-1]
            avg_activity = float(np.mean(spikes))
            spike_count = int(np.sum(spikes))
            avalanche = net.history['avalanche_sizes'][-1] if net.history['avalanche_sizes'] else 0
            logger.info({"event": "step_complete", "step": t, "total_latency_ms": total_latency, "avg_activity": avg_activity, "spike_count": spike_count, "avalanche_size": avalanche})
        except Exception as e:
            logger.error({"event": "step_error", "step": t, "error": str(e)})
            raise
    visualize_unified(net, args.steps)
    # Summarise logs and clean up
    from src.log_summarizer import main as summarise_logs
    summarise_logs()
    logger.info({"event": "summary_generated", "status": "complete"})
    logger.info({"event": "simulation_end", "steps": args.steps, "final_latency_ms": net.history['latencies'][-1]})

if __name__ == '__main__':
    main()
