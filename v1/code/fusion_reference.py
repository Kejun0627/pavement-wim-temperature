"""Reference constant convex fusion; NOT an experiment on supplied A/B outputs.

The original manuscript describes two predictors, but their paired predictions
were not supplied. This module provides only a mathematically exact scalar-gate
calibration baseline for future paired predictions from separately held-out data.

Usage in a future study:
    gate = ConvexFusionCalibrator('mape').fit(a_cal, b_cal, y_cal)
    fused = gate.predict(a_future, b_future)  # no current y is accepted

Run --self-test for small synthetic algebra checks, never empirical claims.
"""
from pathlib import Path
import argparse, json
import numpy as np

def _arrays(a,b,y=None):
    a=np.asarray(a,dtype=float).reshape(-1);b=np.asarray(b,dtype=float).reshape(-1)
    if a.shape!=b.shape or not len(a):raise ValueError('A and B must be nonempty matched vectors')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Predictions must be finite')
    if y is None:return a,b
    y=np.asarray(y,dtype=float).reshape(-1)
    if y.shape!=a.shape or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Reference mass must be finite, positive and matched')
    return a,b,y

class ConvexFusionCalibrator:
    """Fit one constant lambda in [0,1] on a separate calibration set.

    Minimize empirical MSE or empirical MAPE exactly. Conditional gates depending
    on event features are not implemented; this is the constant-z special case.
    This class neither discovers A/B complementarity nor guarantees future gain.
    """
    def __init__(self,objective='mape'):
        if objective not in ('mse','mape'):raise ValueError('objective must be mse or mape')
        self.objective=objective
    def fit(self,a,b,y):
        a,b,y=_arrays(a,b,y);d=b-a
        active=d!=0
        if not active.any():lam=0.0
        elif self.objective=='mse':
            # Uncentered second moments retain both forecast bias and correlation.
            lam=float(np.clip(-np.dot(a-y,d)/np.dot(d,d),0,1))
        else:
            # Projection before weighted median has the same constrained minimizer.
            # It also prevents large out-of-range ratios dominating numeric storage.
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                ratios=np.clip((y[active]-a[active])/d[active],0,1)
                weights=np.abs(d[active])/y[active]
            order=np.argsort(ratios,kind='stable');ratios=ratios[order];weights=weights[order]
            cumulative=np.cumsum(weights/weights.sum())
            lam=float(ratios[min(np.searchsorted(cumulative,.5,side='left'),len(ratios)-1)])
        self.lambda_=lam;self.n_calibration_=len(a);self.n_disagree_=int(active.sum())
        return self
    def predict(self,a,b):
        if not hasattr(self,'lambda_'):raise RuntimeError('Fit using separate calibration predictions first')
        a,b=_arrays(a,b)
        return a+self.lambda_*(b-a)
    def parameters(self):
        if not hasattr(self,'lambda_'):raise RuntimeError('Calibrator not fitted')
        return dict(objective=self.objective,lambda_value=self.lambda_,n_calibration=self.n_calibration_,n_disagree=self.n_disagree_,gate='constant',current_mass_required_for_prediction=False)

def self_test():
    checks=[]
    # Analytic MSE interior optimum: -e_A dot d / ||d||^2 = 2.5/3.
    a=np.array([1.,3.,4.]);b=np.array([2.,2.,5.]);y=np.array([2.,2.,4.5])
    gate=ConvexFusionCalibrator('mse').fit(a,b,y)
    assert np.isclose(gate.lambda_,5/6)
    checks.append('MSE interior optimum equals 5/6')
    # Weighted-median optimum with unequal relative-error weights.
    r=np.array([-1.,.2,.7,2.]);d=np.array([1.,2.,3.,4.]);y=np.full(4,10.);a=y-r*d;b=a+d
    gate=ConvexFusionCalibrator('mape').fit(a,b,y)
    assert np.isclose(gate.lambda_,.7)
    checks.append('MAPE weighted median equals 0.7; unequal weights are used')
    # Direction of disagreement is immaterial because MAPE uses |d|/y.
    a=np.array([10.,8.,8.,5.]);b=np.array([6.,12.,12.,5.]);y=np.array([9.,9.,10.,7.])
    for objective in ['mse','mape']:
        gate=ConvexFusionCalibrator(objective).fit(a,b,y)
        grid=np.linspace(0,1,10001);pred=a[:,None]+(b-a)[:,None]*grid
        loss=((pred-y[:,None])**2).mean(axis=0) if objective=='mse' else (np.abs(pred-y[:,None])/y[:,None]).mean(axis=0)
        fitted=gate.predict(a,b)
        attained=np.mean((fitted-y)**2) if objective=='mse' else np.mean(np.abs(fitted-y)/y)
        assert attained<=loss.min()+1e-12
        assert np.all(fitted>=np.minimum(a,b)) and np.all(fitted<=np.maximum(a,b))
        inverse=ConvexFusionCalibrator(objective).fit(a[::-1],b[::-1],y[::-1])
        assert np.isclose(gate.lambda_,inverse.lambda_)
    checks.append('Both losses attain dense-grid lower bound with mixed-sign d and d=0')
    checks.append('Predictions lie between A and B and calibration ordering is irrelevant')
    for objective in ['mse','mape']:
        for expected,target in [(0.,1.),(1.,5.)]:
            gate=ConvexFusionCalibrator(objective).fit([2.],[3.],[target])
            assert gate.lambda_==expected
        gate=ConvexFusionCalibrator(objective).fit([1.,2.],[1.,2.],[3.,4.])
        assert gate.lambda_==0 and np.array_equal(gate.predict([1.,2.],[1.,2.]),[1.,2.])
    checks.append('Boundary projection and identical-forecast fallback are correct')
    try:ConvexFusionCalibrator('mape').fit([1],[2],[0])
    except ValueError:checks.append('Nonpositive reference mass rejected')
    else:raise AssertionError('Missing reference-domain validation')
    report={'status':'pass','test_type':'synthetic mathematical/algebraic unit tests only','real_AB_predictions_available':False,'empirical_A_B_performance_claim':False,'checks':checks}
    out=Path(__file__).resolve().parents[1]/'audit'/'fusion_algebra_verification.json'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test()
    else:p.print_help()
