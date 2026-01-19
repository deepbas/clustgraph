#!/usr/bin/env python3
"""
Experiment runner script for legal document clustering.
Supports both minimal and optimal configurations.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_minimal_experiment(dataset, fraction, use_gpu, skip_visualization):
    """Run experiment with minimal configuration."""
    cmd = [
        sys.executable, 'main.py',
        '--dataset', dataset,
        '--fraction', str(fraction),
        '--output', f'./results_{dataset}_minimal',
        '--figures', f'./figures_{dataset}_minimal'
    ]

    if use_gpu:
        cmd.append('--use-gpu')

    if skip_visualization:
        cmd.append('--skip-visualization')

    print(f"🚀 Running minimal experiment for {dataset} (fraction={fraction})")
    print(f"Command: {' '.join(cmd)}")
    print("-" * 60)

    subprocess.run(cmd)


def run_optimal_experiment(dataset, fraction, use_gpu, skip_visualization, skip_hybrid):
    """Run experiment with optimal configuration."""
    cmd = [
        sys.executable, 'main_optimal.py',
        '--dataset', dataset,
        '--fraction', str(fraction),
        '--output', f'./results_{dataset}_optimal',
        '--figures', f'./figures_{dataset}_optimal'
    ]

    if use_gpu:
        cmd.append('--use-gpu')

    if skip_visualization:
        cmd.append('--skip-visualization')

    if skip_hybrid:
        cmd.append('--skip-hybrid')

    print(f"🚀 Running optimal experiment for {dataset} (fraction={fraction})")
    print(f"Command: {' '.join(cmd)}")
    print("-" * 60)

    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(description='Run legal document clustering experiments')

    parser.add_argument('mode', choices=['minimal', 'optimal'],
                        help='Experiment mode (minimal or optimal)')
    parser.add_argument('--dataset', type=str, default='acord',
                        choices=['acord', 'cuad'],
                        help='Dataset to use')
    parser.add_argument('--fraction', type=float, default=0.5,
                        help='Fraction of dataset to use (0.0 to 1.0)')
    parser.add_argument('--use-gpu', action='store_true',
                        help='Use GPU acceleration')
    parser.add_argument('--skip-visualization', action='store_true',
                        help='Skip generating visualizations')
    parser.add_argument('--skip-hybrid', action='store_true',
                        help='Skip hybrid experiments (optimal mode only)')

    args = parser.parse_args()

    # Verify files exist
    if args.mode == 'minimal':
        if not Path('main.py').exists():
            print("❌ Error: main.py not found!")
            sys.exit(1)
    else:
        if not Path('main_optimal.py').exists():
            print("❌ Error: main_optimal.py not found!")
            sys.exit(1)

    # Run experiment
    if args.mode == 'minimal':
        run_minimal_experiment(
            args.dataset,
            args.fraction,
            args.use_gpu,
            args.skip_visualization
        )
    else:
        run_optimal_experiment(
            args.mode,
            args.fraction,
            args.use_gpu,
            args.skip_visualization,
            args.skip_hybrid
        )


if __name__ == '__main__':
    main()
