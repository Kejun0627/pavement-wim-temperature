"""Training-only, cross-fitted thermal calibration of positive amplitudes.

Forward model: log(amplitude_j) = m_j(log mass, speed, type, shape)
                                  + phi(thermal state)^T beta_j + error.
The residualized thermal coefficient is an associative calibration parameter,
not an identified causal temperature effect. No common load exponent is imposed.

fit_transform produces day-group out-of-fold calibrated training amplitudes;
each gain estimator itself uses inner group cross-fitting of ridge nuisances.
transform uses only observed thermal covariates and amplitudes, never mass.
See ../theory/thermal_calibration_design.txt for assumptions and proofs.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

LEGACY_AMPLITUDES = ['imp_v', 'imp_env', 'imp_per_axle', 'v_peak', 'mean_amp', 'P_west']
DEFAULT_SHAPE = [f'w_evt_share{k}' for k in range(11, 15)] + ['w_evt_spatial_width']


def _array(d, cols):
    return d[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)


def _fill(a, median=None):
    a = np.asarray(a, dtype=float).copy()
    a[~np.isfinite(a)] = np.nan
    if median is None:
        median = np.array([np.nanmedian(v) if np.isfinite(v).any() else 0.0 for v in a.T])
    a = np.where(np.isfinite(a), a, median)
    return a, np.asarray(median)


def _groups(g, n):
    if g is None:
        raise ValueError('Explicit day/acquisition groups are required; no row-wise fallback.')
    g = np.asarray(g)
    if len(g) != n or pd.isna(g).any():
        raise ValueError('groups must contain one nonmissing group for each row.')
    return g.astype(str)


class _ThermalBasis:
    """Small polynomial basis, centered at a supported training reference row."""
    def __init__(self, mode, quadratic):
        self.mode, self.quadratic = mode, quadratic

    def _raw(self, d):
        tp_col = next((c for c in ['T_plate_mean', 'Tp'] if c in d), None)
        ta_col = next((c for c in ['T_air', 'Tair'] if c in d), None)
        if tp_col is None:
            raise ValueError('T_plate_mean (or Tp) is required.')
        tp = pd.to_numeric(d[tp_col], errors='coerce').to_numpy(float)
        if 'thermal_contrast' in d:
            contrast = pd.to_numeric(d.thermal_contrast, errors='coerce').to_numpy(float)
        elif ta_col is not None:
            contrast = tp - pd.to_numeric(d[ta_col], errors='coerce').to_numpy(float)
        else:
            raise ValueError('thermal_contrast or T_air/Tair is required.')
        out = [tp, contrast]
        if self.mode == 'memory':
            if 'thermal_delta6' not in d:
                raise ValueError('thermal_delta6 is required for memory calibration.')
            out.append(pd.to_numeric(d.thermal_delta6, errors='coerce').to_numpy(float))
        return np.column_stack(out)

    def fit(self, d, reference_raw=None):
        raw = self._raw(d)
        x, self.median = _fill(raw)
        self.mean = np.mean(x, axis=0)
        self.scale = np.std(x, axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        if reference_raw is None:
            # Choose an observed complete row closest to the component medians.
            distance = np.sum(((x - self.median) / self.scale) ** 2, axis=1)
            complete = np.isfinite(raw).all(axis=1)
            if complete.any():
                distance[~complete] = np.inf
            reference_raw = x[int(np.argmin(distance))]
        self.reference_raw = np.asarray(reference_raw, dtype=float)
        self.reference_basis = self._expand((self.reference_raw - self.mean)[None, :] / self.scale)[0]
        self.names = ['Tp_standardized'] + (['Tp_standardized_squared'] if self.quadratic else []) + ['Tp_minus_Tair_standardized']
        if self.mode == 'memory':
            self.names += ['thermal_delta6_standardized']
        return self

    def _expand(self, z):
        parts = [z[:, 0]]
        if self.quadratic:
            parts.append(z[:, 0] ** 2)
        parts.extend(z[:, k] for k in range(1, z.shape[1]))
        return np.column_stack(parts)

    def transform(self, d):
        x, _ = _fill(self._raw(d), self.median)
        return self._expand((x - self.mean) / self.scale)

    def anchored(self, d):
        return self.transform(d) - self.reference_basis


class _NuisanceDesign:
    """Ridge design fitted inside each nuisance fold; mass is used here only."""
    def __init__(self, shape_columns):
        self.shape_columns = shape_columns

    def _raw(self, d, y):
        speed_col = next((c for c in ['v_kmh', 'speed_kmh'] if c in d), None)
        if speed_col is None:
            raise ValueError('v_kmh or speed_kmh is required for training controls.')
        speed = pd.to_numeric(d[speed_col], errors='coerce').to_numpy(float)
        speed = np.where(speed > 0, speed, np.nan)
        return np.column_stack([np.log(y), np.log(speed)])

    @staticmethod
    def _type(d):
        if 'axle_type' in d:
            return d.axle_type.fillna('missing').astype(str).to_numpy()
        type_cols = sorted(c for c in d if c.startswith('type_'))
        if type_cols:
            a = _array(d, type_cols)
            ix = np.argmax(np.nan_to_num(a), axis=1)
            return np.array([type_cols[k] if np.nanmax(a[i]) > 0 else 'unknown' for i, k in enumerate(ix)])
        return np.repeat('unknown', len(d))

    def fit(self, d, y):
        a, self.median = _fill(self._raw(d, y))
        self.spline = SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation='linear').fit(a)
        self.levels = np.unique(self._type(d))
        axle_col = next((c for c in ['n_axle', 'axles'] if c in d), None)
        self.numeric = ([axle_col] if axle_col else []) + [c for c in self.shape_columns if c in d]
        _, self.num_median = _fill(_array(d, self.numeric))
        x = self._matrix(d, y)
        self.scaler = StandardScaler().fit(x)
        return self

    def _matrix(self, d, y):
        a, _ = _fill(self._raw(d, y), self.median)
        sp = self.spline.transform(a)
        ty = (self._type(d)[:, None] == self.levels[None, :]).astype(float)
        num, _ = _fill(_array(d, self.numeric), self.num_median)
        # Type-specific mass slopes; other smooth terms are pooled.
        interactions = a[:, [0]] * ty
        return np.column_stack([sp, ty, interactions, num, a[:, 0] * a[:, 1]])

    def transform(self, d, y):
        return self.scaler.transform(self._matrix(d, y))


class ThermalCalibrator:
    """Calibrate selected amplitude columns with nested grouped cross-fitting.

    Parameters
    ----------
    amplitude_columns : list[str] or None
        None selects available legacy amplitudes plus columns beginning p_amp.
    strength : float
        Multiplicative shrinkage of estimated log-gain, typically 0, .5 or 1.
    thermal_mode : {'instant', 'memory'}
        memory adds the already causally constructed thermal_delta6 feature.
    ridge_alpha : float
        Nonnegative penalty added to V.T @ V; finite-sample shrinkage is biased.
    nuisance_alpha : float
        Ridge penalty for the smooth conditional-mean controls.
    shape_columns : list[str] or None
        None uses four spatial shares and width if present. [] excludes shape.
    """
    def __init__(self, amplitude_columns=None, strength=1.0, thermal_mode='memory',
                 ridge_alpha=1.0, nuisance_alpha=10.0, n_splits=3,
                 shape_columns=None, quadratic=True, log_floor=1e-15):
        self.amplitude_columns = amplitude_columns
        self.strength = float(strength)
        self.thermal_mode = thermal_mode
        self.ridge_alpha = float(ridge_alpha)
        self.nuisance_alpha = float(nuisance_alpha)
        self.n_splits = int(n_splits)
        self.shape_columns = DEFAULT_SHAPE if shape_columns is None else list(shape_columns)
        self.quadratic = bool(quadratic)
        self.log_floor = float(log_floor)

    def _setup(self, d, y, groups):
        if self.thermal_mode not in ('instant', 'memory'):
            raise ValueError('thermal_mode must be instant or memory.')
        if self.n_splits < 2 or self.ridge_alpha < 0 or self.nuisance_alpha < 0 or self.log_floor <= 0:
            raise ValueError('Invalid fold count, ridge penalty or log floor.')
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(d) or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('y must be finite positive mass, aligned with the DataFrame rows.')
        g = _groups(groups, len(d))
        self.columns_ = list(self.amplitude_columns) if self.amplitude_columns is not None else [c for c in d if c in LEGACY_AMPLITUDES or c.startswith('p_amp')]
        if not self.columns_:
            raise ValueError('No amplitude columns selected.')
        if len(set(self.columns_)) != len(self.columns_):
            raise ValueError('Amplitude column names must be unique.')
        a = _array(d, self.columns_)
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError('Amplitude columns must be finite and nonnegative.')
        self.reference_raw_ = _ThermalBasis(self.thermal_mode, self.quadratic).fit(d).reference_raw
        return y, g

    def _fit_gain(self, d, y, groups):
        basis = _ThermalBasis(self.thermal_mode, self.quadratic).fit(d, self.reference_raw_)
        b = basis.transform(d)
        a = _array(d, self.columns_)
        loga = np.log(np.maximum(a, self.log_floor))
        joint = np.column_stack([loga, b])
        oof = np.empty_like(joint)
        ng = len(np.unique(groups))
        if ng < 2:
            raise ValueError('At least two groups are needed inside each gain-estimation fold.')
        inner_folds = []
        for tr, va in GroupKFold(min(self.n_splits, ng)).split(d, groups=groups):
            design = _NuisanceDesign(self.shape_columns).fit(d.iloc[tr], y[tr])
            reg = Ridge(alpha=self.nuisance_alpha).fit(design.transform(d.iloc[tr], y[tr]), joint[tr])
            oof[va] = reg.predict(design.transform(d.iloc[va], y[va]))
            inner_folds.append({'train_groups': sorted(np.unique(groups[tr]).tolist()), 'heldout_groups': sorted(np.unique(groups[va]).tolist())})
        r = loga - oof[:, :len(self.columns_)]
        v = b - oof[:, len(self.columns_):]
        gram = v.T @ v
        beta = np.linalg.solve(gram + self.ridge_alpha * np.eye(gram.shape[0]), v.T @ r) if self.ridge_alpha > 0 else np.linalg.lstsq(v, r, rcond=None)[0]
        eig = np.linalg.eigvalsh(gram / len(d))
        residual_variance = np.var(v, axis=0)
        diagnostics = {
            'n': len(d), 'n_groups': ng, 'thermal_basis': basis.names,
            'reference_raw': basis.reference_raw.tolist(),
            'beta': beta.tolist(), 'gram_eigenvalues_per_row': eig.tolist(),
            'gram_condition_number': float(np.linalg.cond(gram)),
            'residual_thermal_variance': residual_variance.tolist(),
            'n_zero_amplitudes': int(np.sum(a == 0)), 'inner_folds': inner_folds,
        }
        return basis, beta, diagnostics

    def fit(self, X, y, groups=None):
        y, g = self._setup(X, y, groups)
        self.basis_, self.beta_, self.diagnostics_ = self._fit_gain(X, y, g)
        self.training_groups_ = sorted(np.unique(g).tolist())
        return self

    def fit_transform(self, X, y, groups=None):
        y, g = self._setup(X, y, groups)
        ng = len(np.unique(g))
        if ng < 3:
            raise ValueError('Nested grouped cross-fitting requires at least three distinct groups.')
        gain = np.empty((len(X), len(self.columns_)), dtype=float)
        self.outer_folds_ = []
        for tr, va in GroupKFold(min(self.n_splits, ng)).split(X, groups=g):
            basis, beta, diag = self._fit_gain(X.iloc[tr], y[tr], g[tr])
            gain[va] = basis.anchored(X.iloc[va]) @ beta
            self.outer_folds_.append({'train_groups': sorted(np.unique(g[tr]).tolist()), 'heldout_groups': sorted(np.unique(g[va]).tolist()), 'diagnostics': diag})
        self.oof_log_gain_ = pd.DataFrame(gain, index=X.index, columns=self.columns_)
        self.basis_, self.beta_, self.diagnostics_ = self._fit_gain(X, y, g)
        self.diagnostics_['outer_folds'] = self.outer_folds_
        self.diagnostics_['max_abs_oof_log_gain'] = float(np.max(np.abs(gain)))
        self.training_groups_ = sorted(np.unique(g).tolist())
        return self._apply(X, gain)

    def _apply(self, X, gain):
        if self.strength == 0:
            return X[self.columns_].copy()
        a = _array(X, self.columns_)
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError('Amplitude columns must be finite and nonnegative.')
        out = a * np.exp(-self.strength * gain)
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite calibrated amplitude; inspect extrapolation/overlap diagnostics.')
        return pd.DataFrame(out, index=X.index, columns=self.columns_)

    def log_gain(self, X):
        if not hasattr(self, 'beta_'):
            raise RuntimeError('Calibrator has not been fitted.')
        return pd.DataFrame(self.basis_.anchored(X) @ self.beta_, index=X.index, columns=self.columns_)

    def transform(self, X):
        return self._apply(X, self.log_gain(X).to_numpy())
