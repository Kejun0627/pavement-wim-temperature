"""Target-free reimplementation of the supplied step2 feature equations.

The supplied dominant channel and assisted event window are required. Integrals
retain the historical numerical convention in g, including P_west (a response
proxy, NOT a calibrated force). No reference mass or axle loads are read.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.signal import hilbert,find_peaks

def extract_baseline(raw,channel,i0,i1,speed_kmh,n_axle,fs=1000.,mv_per_g=1350.):
    if channel not in raw:raise ValueError(f'Missing dominant channel {channel}')
    x=pd.to_numeric(raw[channel],errors='raise').to_numpy(float)
    if not np.isfinite(x).all():raise ValueError('Nonfinite waveform samples; no silent reindexing')
    if not np.isfinite([speed_kmh,n_axle,fs,mv_per_g]).all() or speed_kmh<=0 or n_axle<1 or int(n_axle)!=n_axle or fs<=0 or mv_per_g<=0:
        raise ValueError('Finite positive speed/calibration and integer positive axle count required')
    if not np.isfinite([i0,i1]).all() or int(i0)!=i0 or int(i1)!=i1 or not 0<=i0<=i1<len(x):
        raise ValueError('Event window must use integer indices within the supplied clip; no silent clipping')
    x=x/mv_per_g;x=x-x.mean();lo=int(i0);hi=int(i1)+1;sig=x[lo:hi];n=len(sig)
    if n<100:raise ValueError('Invalid event window; supply corrected metadata')
    dt=1/fs;eps=np.finfo(float).eps;e=np.convolve(np.abs(hilbert(sig)),np.ones(15)/15,mode='same');emax=max(e.max(),eps);vms=speed_kmh/3.6
    pk,_=find_peaks(e,prominence=.2*emax,distance=max(int(.4*1.30*fs/vms),5))
    sp=np.abs(np.fft.rfft(sig*np.hanning(n)))**2;fr=np.fft.rfftfreq(n,dt);tot=max(sp.sum(),eps);p=sp/tot
    displacement=np.cumsum(np.cumsum(sig)*dt)*dt;peak=float(np.max(np.abs(displacement-np.linspace(displacement[0],displacement[-1],n))))
    return dict(imp_v=float(np.abs(sig).sum()*dt),imp_env=float(e.sum()*dt),imp_per_axle=float(e.sum()*dt/max(n_axle,1)),v_peak=float(np.max(np.abs(np.cumsum(sig)*dt))),dur_ms=float(n/fs*1000),axpk_gap=float(np.median(np.diff(pk))/fs*1000) if len(pk)>=2 else 0.,axpk_n=float(len(pk)),fwhm=float(np.sum(e>=.5*emax)/fs*1000),mean_amp=float(np.mean(np.abs(sig))),sb4=float(sp[(fr>=80)&(fr<150)].sum()/tot),ent_n=float(-np.sum(p*np.log(p+eps))/np.log(len(p))),P_west=8*8e7*.96**2*peak,v_kmh=float(speed_kmh),n_axle=float(n_axle))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cols=['ts','file','pk_col','i0_local','i1_local','speed_kmh','n_axle'];events=pd.read_csv(a.dataset/'02_标签与温度'/'labels.csv',usecols=cols);rows=[]
    for r in events.itertuples():
        raw=pd.read_csv(a.dataset/'01_原始振动'/r.file)
        rows.append(dict(ts=r.ts,**extract_baseline(raw,r.pk_col,r.i0_local,r.i1_local,r.speed_kmh,r.n_axle)))
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False);print(f'Extracted {len(rows)} baseline feature rows without mass labels')

if __name__=='__main__':main()
