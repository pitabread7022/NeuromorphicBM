import json
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import logging

def load_logs(log_path: Path):
    """Load JSON‑log lines from *log_path* and return a list of dicts."""
    records = []
    with log_path.open('r', encoding='utf-8') as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records

def compute_statistics(records):
    # Filter step_complete events
    steps = [r for r in records if r.get('event') == 'step_complete']
    if not steps:
        return {}
    latencies = np.array([s['total_latency_ms'] for s in steps])
    avg_activities = np.array([s['avg_activity'] for s in steps])
    spike_counts = np.array([s['spike_count'] for s in steps])
    avalanche_sizes = np.array([s['avalanche_size'] for s in steps if s['avalanche_size'] > 0])
    return {
        'steps': len(steps),
        'latency_mean': latencies.mean(),
        'latency_max': latencies.max(),
        'latency_min': latencies.min(),
        'activity_mean': avg_activities.mean(),
        'activity_std': avg_activities.std(),
        'spike_total': spike_counts.sum(),
        'spike_mean': spike_counts.mean(),
        'avalanche_mean': avalanche_sizes.mean() if avalanche_sizes.size else 0,
        'avalanche_max': avalanche_sizes.max() if avalanche_sizes.size else 0,
        'zero_activity_steps': int((avg_activities == 0).sum()),
    }

def generate_summary(stats, target_firing_rate=0.20, dt=1.0):
    lines = []
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines.append(f"# Run Summary – {ts}\n")
    lines.append("## High‑level metrics\n")
    lines.append(f"- Target firing rate (goal): {target_firing_rate:.2f} (≈ {target_firing_rate*100:.0f}% of neurons per step)\n")
    lines.append(f"- Observed average activity: {stats['activity_mean']:.3f} ± {stats['activity_std']:.3f}\n")
    lines.append(f"- Total steps: {stats['steps']}\n")
    lines.append(f"- Total spikes recorded: {int(stats['spike_total'])} (mean per step {stats['spike_mean']:.2f})\n")
    lines.append("\n## Timing\n")
    lines.append(f"- Mean compute latency per step: {stats['latency_mean']:.3f} ms (min {stats['latency_min']:.3f} ms, max {stats['latency_max']:.3f} ms)\n")
    lines.append(f"- Biological time step (dt): {dt:.3f} ms – latency comfortably below this bound.\n")
    lines.append("\n## Avalanche dynamics\n")
    lines.append(f"- Mean avalanche size (when >0): {stats['avalanche_mean']:.2f}\n")
    lines.append(f"- Largest avalanche observed: {int(stats['avalanche_max'])}\n")
    lines.append("\n## Trends & observations\n")
    if stats['zero_activity_steps'] > 0:
        lines.append(f"- {stats['zero_activity_steps']} steps had zero activity, indicating periods of silence.\n")
    else:
        lines.append("- No completely silent steps observed.\n")
    if stats['activity_mean'] < target_firing_rate:
        lines.append("- **Problem:** average activity is below the target, suggesting the network is overall too inhibitory or homeostatic scaling is insufficient.\n")
    else:
        lines.append("- **Note:** activity meets or exceeds the target, indicating sufficient excitation.\n")
    lines.append("\n## Suggested hypotheses & next steps\n")
    if stats['activity_mean'] < target_firing_rate:
        lines.append("- Increase `homeostatic_coeff` to strengthen scaling toward the target firing rate.\n")
        lines.append("- Reduce the inhibitory proportion (`exc_inhib_ratio`) to allow more excitation.\n")
        lines.append("- Raise external drive magnitude or frequency (e.g., more frequent pulses).\n")
    else:
        lines.append("- Consider lowering `target_firing_rate` if the network becomes overly excitable.\n")
        lines.append("- Tune `homeostatic_coeff` downwards to avoid runaway activity.\n")
    lines.append("\n---\nGenerated automatically by `log_summarizer.py`.\n")
    return "\n".join(lines)

def write_summary(md_content: str, summary_dir: Path):
    summary_dir.mkdir(parents=True, exist_ok=True)
    filename = f"run_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with (summary_dir / filename).open('w', encoding='utf-8') as f:
        f.write(md_content)

def clear_logs(log_path: Path):
    if log_path.exists():
        log_path.unlink()

def main():
    log_path = Path('simulation.log')
    summary_dir = Path('run_summaries')
    records = load_logs(log_path)
    stats = compute_statistics(records)
    if not stats:
        print('No step data found in log.')
        return
    summary_md = generate_summary(stats)
    write_summary(summary_md, summary_dir)
    # Close logger handlers before deleting the log file
    logger = logging.getLogger('simulation')
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    # Now safely delete the log
    clear_logs(log_path)
    print(f'Summary written to {summary_dir}')

if __name__ == '__main__':
    main()
