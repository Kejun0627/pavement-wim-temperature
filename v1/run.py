"""Run the first study with user-supplied data and chronological cutoffs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


CODE = Path(__file__).resolve().parent / 'code'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--waveforms', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoffs', nargs=3, required=True,
                        metavar=('TRAIN_END', 'VALIDATION_END', 'CALIBRATION_END'))
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Use an empty output directory for a new experiment')
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        WIM_DATASET=str(args.dataset.resolve()),
        WIM_WAVEFORMS=str(args.waveforms.resolve()),
        WIM_V1_OUTPUT=str(output),
        WIM_V1_CUTOFFS=','.join(args.cutoffs),
    )
    if args.baseline:
        environment['WIM_BASELINE'] = str(args.baseline.resolve())
    else:
        environment.pop('WIM_BASELINE', None)

    # Freeze all three families on the validation period before any test scoring.
    stages = [
        ('experiment.py', '--stage', 'development'),
        ('compact_baselines.py',),
        ('compact_physics.py', '--stage', 'development'),
        ('experiment.py', '--stage', 'final'),
        ('compact_final.py', '--run'),
        ('compact_physics.py', '--stage', 'final'),
        ('export_compact_models.py',),
    ]
    for script, *options in stages:
        print(f'Running {script} {" ".join(options)}', flush=True)
        subprocess.run([sys.executable, str(CODE / script), *options],
                       env=environment, check=True)


if __name__ == '__main__':
    main()
