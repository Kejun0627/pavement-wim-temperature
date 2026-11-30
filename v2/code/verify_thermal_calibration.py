"""Targeted leakage/anchoring checks; development data only, no model scoring."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from sklearn.model_selection import GroupKFold
from thermal_calibration import ThermalCalibrator, LEGACY_AMPLITUDES

from run_experiments import load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--waveforms',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--train-end',required=True,help='Last training day, YYYY-MM-DD')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    d = load_data(args.dataset,waveforms=args.waveforms,baseline=args.baseline)
    d = d[d.date <= args.train_end].copy()
    y = d.gross_weight_t.to_numpy(float)
    g = d.date.to_numpy()
    start = time.perf_counter()
    m = ThermalCalibrator(amplitude_columns=LEGACY_AMPLITUDES)
    z = m.fit_transform(d, y, groups=g)
    elapsed = time.perf_counter() - start
    changed = d.copy()
    changed['gross_weight_t'] = 1e6
    changed['plate'] = 'not_used'
    assert np.array_equal(m.transform(d).to_numpy(), m.transform(changed).to_numpy())
    removed = d.drop(columns=['gross_weight_t', 'plate', 'v_kmh', 'n_axle', 'axle_type'], errors='ignore')
    assert np.array_equal(m.transform(d).to_numpy(), m.transform(removed).to_numpy())
    # Changing labels exclusively in an outer held-out fold cannot change that
    # fold's calibrated training features; final full-training beta can change.
    _, held = next(GroupKFold(3).split(d, groups=g.astype(str)))
    y_changed = y.copy()
    y_changed[held] *= 1.7
    other = ThermalCalibrator(amplitude_columns=LEGACY_AMPLITUDES)
    z_changed = other.fit_transform(d, y_changed, groups=g)
    own_label_error = float(np.max(np.abs(z.iloc[held].to_numpy() - z_changed.iloc[held].to_numpy())))
    assert own_label_error == 0.0
    ref = d.iloc[[0]].copy()
    ref['T_plate_mean'] = m.reference_raw_[0]
    ref['thermal_contrast'] = m.reference_raw_[1]
    ref['T_air'] = m.reference_raw_[0] - m.reference_raw_[1]
    ref['thermal_delta6'] = m.reference_raw_[2]
    anchor_error = float(np.max(np.abs(m.log_gain(ref).to_numpy())))
    assert anchor_error == 0.0
    m.strength = 0
    assert m.transform(d).equals(d[LEGACY_AMPLITUDES])
    m.strength = 1
    zero = d.iloc[[0]].copy()
    zero[LEGACY_AMPLITUDES] = 0.0
    assert np.all(m.transform(zero).to_numpy() == 0)
    for fold in m.outer_folds_:
        assert set(fold['train_groups']).isdisjoint(fold['heldout_groups'])
        for inner in fold['diagnostics']['inner_folds']:
            assert set(inner['train_groups']).isdisjoint(inner['heldout_groups'])
            assert set(inner['train_groups'] + inner['heldout_groups']).isdisjoint(fold['heldout_groups'])
    result = {
        'scope': 'Property checks on the specified training history.',
        'training_end': args.train_end,
        'n': len(d), 'n_days': len(np.unique(g)), 'fit_transform_seconds': elapsed,
        'heldout_fold_label_perturbation_max_abs_error': own_label_error,
        'anchor_log_gain_max_abs_error': anchor_error,
        'transform_ignores_labels_and_nonthermal_controls': True,
        'strength_zero_exact_identity': True, 'zero_amplitude_preserved': True,
        'nested_group_disjointness': True, 'diagnostics': m.diagnostics_,
    }
    out = args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k != 'diagnostics'}, indent=2))


if __name__ == '__main__':
    main()
