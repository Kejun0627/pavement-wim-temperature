"""Target-free physics-motivated descriptors of assisted vibration events.

Contract: --dataset contains 01_原始振动/*.csv (acce11..acce15, mV),
02_标签与温度/vib_index.csv (ts,file,i0_local,i1_local), and labels.csv
(ONLY ts,speed_kmh,n_axle are read). Sampling rate defaults to 1000 Hz.
No mass, axle load, plate identifier or mass-band column is read.

All signal operations are per event, without population fitting. Stored windows
and axle-count/speed assistance are explicitly used. Inferred peak groups are
response groups, not validated axles. Modal frequency and decay are descriptive
proxies, not independently identified pavement stiffness or damping.

Envelope integrals: g*s. Acceleration-square integrals: g^2*s, not force energy.
Homogeneity degrees apply to common scaling of ALL five complete input channels
(including noise). Correct for a fitted magnitude A with X/A**degree before
putting nonzero-degree features in a scale-invariant model correction.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, hashlib, io, json, platform, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert, find_peaks, peak_widths

VERSION='2.0.0'
CHANNELS=[f'acce{j}' for j in range(11,16)]
PAIR_INDEX=[(0,1),(1,2),(2,3),(3,4),(0,4)]
EPS=1e-20


def moments_psd(x,fs):
    n=len(x);win=np.hanning(n)
    p=np.abs(np.fft.rfft(x*win[:,None],axis=0))**2
    p*=2/max(n*np.sum(win**2),EPS);p[0]*=.5
    if n%2==0:p[-1]*=.5
    return np.fft.rfftfreq(n,1/fs),p


def frame_fft(x,n,hop):
    n=min(int(n),len(x));hop=max(1,int(hop))
    frames=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::hop]
    frames=np.transpose(frames,(0,2,1))
    return np.fft.rfft(frames*np.hanning(n)[None,:,None],axis=1),n


def features_from_array(raw,i0,i1,speed_kmh,n_axle,fs=1000.,mv_per_g=1350.):
    if raw.ndim!=2 or raw.shape[1]!=5 or len(raw)<100 or not np.isfinite(raw).all():
        raise ValueError('Require finite n x 5 waveform, n>=100')
    if not np.isfinite(speed_kmh) or speed_kmh<=0 or not 1<=n_axle<=8:raise ValueError('Invalid assisted speed/axle count')
    x=raw/mv_per_g;x=x-np.median(x,axis=0)
    lo=max(0,int(i0));hi=min(len(x),int(i1)+1)
    if hi-lo<100:raise ValueError('Event window contains fewer than 100 samples')
    ev=x[lo:hi];n=len(ev);v=speed_kmh/3.6
    guard=max(1,round(.05*fs))
    before=x[:max(0,lo-guard)];after=x[min(len(x),hi+guard):]
    noise=np.concatenate([before,after])
    fallback=len(noise)<100
    if fallback:
        width=min(round(.15*fs),len(x)//5);noise=np.r_[x[:width],x[-width:]]
    noise=noise-np.median(noise,axis=0)
    mad=1.4826*np.median(np.abs(noise),axis=0)
    bounded=np.clip(noise,-6*np.maximum(mad,EPS),6*np.maximum(mad,EPS))
    Cn=np.cov(bounded,rowvar=False);Ce=np.cov(ev,rowvar=False)
    noise_scale=max(np.trace(Cn)/5,EPS)
    Cn=.95*Cn+.05*noise_scale*np.eye(5)
    eig_n,Qn=np.linalg.eigh(Cn)
    whitening=(Qn*(1/np.sqrt(np.maximum(eig_n,noise_scale*1e-8))))@Qn.T
    whitened=whitening@Ce@whitening
    ew,Qw=np.linalg.eigh(whitened);ew=np.maximum(ew,0)[::-1];Qw=Qw[:,::-1]
    ec,Qc=np.linalg.eigh(Ce);ec=np.maximum(ec,0)[::-1];Qc=Qc[:,::-1]
    f={};degrees={}
    def put(name,value,degree=0):
        name='p_'+name;value=float(value)
        if not np.isfinite(value):raise ValueError(f'Nonfinite feature {name}')
        f[name]=value;degrees[name]=degree
    put('duration_s',n/fs);put('event_length_m',n/fs*v)
    put('speed_mps',v);put('reference_axles',n_axle)
    put('noise_fallback',fallback);put('noise_samples',len(noise))
    put('noise_rms_total',np.sqrt(np.trace(Cn)),1)
    put('event_rms_total',np.sqrt(np.trace(Ce)),1)
    put('event_square_integral',np.sum(ev**2)/fs,2)
    put('cov_snr_trace',np.trace(whitened)/5)
    put('noise_condition',eig_n[-1]/max(eig_n[0],EPS))
    put('before_after_noise_ratio',np.sqrt(np.mean(before**2)/max(np.mean(after**2),EPS)) if len(before) and len(after) else 1)
    frac=ec/max(ec.sum(),EPS);wf=ew/max(ew.sum(),EPS)
    put('cov_effective_rank',np.exp(-np.sum(frac*np.log(np.maximum(frac,EPS)))))
    put('white_effective_rank',np.exp(-np.sum(wf*np.log(np.maximum(wf,EPS)))))
    put('white_first_eigenvalue',ew[0])
    for j in range(5):
        put(f'cov_eigenfraction{j+1}',frac[j]);put(f'white_eigenfraction{j+1}',wf[j])
        put(f'mode_channel{j+11}_share',Qc[j,0]**2)
    # Broadband envelope groups: no band-filtered peak is labelled an axle.
    env=uniform_filter1d(np.abs(hilbert(x,axis=0)),size=max(3,round(.015*fs)),axis=0,mode='nearest')
    pooled=np.linalg.norm(env,axis=1);e=pooled[lo:hi]
    pk,props=find_peaks(e,prominence=.08*e.max(),distance=max(5,round(.5/v*fs)))
    if len(pk):sel=np.argsort(props['prominences'])[-min(n_axle,len(pk)):];chosen=np.sort(pk[sel])
    else:chosen=np.array([int(np.argmax(e))])
    put('candidate_peak_count',len(pk));put('selected_peak_count',len(chosen))
    put('peak_count_error',len(chosen)-n_axle)
    put('boundary_to_peak_ratio',max(e[0],e[-1])/max(e.max(),EPS))
    put('env_area',e.sum()/fs,1)
    put('spatial_env_area',e.sum()/fs*v,1)
    boundaries=np.r_[0,((chosen[:-1]+chosen[1:])/2).astype(int),n]
    areas=[];mags=[]
    for j in range(8):
        valid=j<len(chosen)
        if valid:
            a,b=boundaries[j:j+2];area=e[a:b].sum()/fs;mag=e[chosen[j]]
            spatial=env[lo+chosen[j]];share=spatial/max(spatial.sum(),EPS)
            center=np.dot(share,np.arange(5));areas.append(area);mags.append(mag)
        else:area=mag=center=0
        put(f'group{j+1}_area',area,1);put(f'group{j+1}_peak',mag,1)
        put(f'group{j+1}_spatial_center',center)
        put(f'group{j+1}_area_fraction',area/max(e.sum()/fs,EPS))
        if j<7:put(f'group{j+1}_next_gap_m',(chosen[j+1]-chosen[j])/fs*v if j+1<len(chosen) else 0)
    put('group_area_cv',np.std(areas)/max(np.mean(areas),EPS))
    put('group_peak_cv',np.std(mags)/max(np.mean(mags),EPS))
    put('front_rear_area_ratio',areas[0]/max(areas[-1],EPS))
    put('front_rear_peak_ratio',mags[0]/max(mags[-1],EPS))
    put('peak_span_m',(chosen[-1]-chosen[0])/fs*v)
    # Envelope duration summaries and spatial response allocation.
    cdf=np.cumsum(e)/max(e.sum(),EPS)
    quant={q:min(np.searchsorted(cdf,q),n-1)/fs for q in [.05,.1,.25,.5,.75,.9,.95]}
    for q0,q1 in [(.05,.95),(.1,.9),(.25,.75)]:put(f'envelope_width{int(q0*100)}_{int(q1*100)}_m',(quant[q1]-quant[q0])*v)
    for j,(a,b) in enumerate(zip(np.linspace(0,n,7).astype(int)[:-1],np.linspace(0,n,7).astype(int)[1:]),1):
        put(f'temporal_sixth{j}_area_fraction',e[a:b].sum()/max(e.sum(),EPS))
    # Spectral modes and PSD signal/noise ratio. Widths are descriptive proxies.
    freq,psd=moments_psd(ev,fs);power=psd.sum(axis=1)
    nf,npower=moments_psd(bounded,fs)
    # Convert bin power to density before interpolation between unequal windows.
    noise_density=npower.sum(axis=1)/(fs/len(bounded))
    noise_psd=np.interp(freq,nf,noise_density)*(fs/n)
    smooth=uniform_filter1d(power,3,mode='nearest')
    candidates,_=find_peaks(smooth,distance=max(1,round(20*n/fs)))
    candidates=candidates[(freq[candidates]>=20)&(freq[candidates]<=min(450,fs/2))]
    ordered=candidates[np.argsort(smooth[candidates])[::-1]][:3]
    fundamental=float(freq[ordered[0]]) if len(ordered) else float(freq[np.argmax(power)])
    for j in range(3):
        if j<len(ordered):
            index=ordered[j];mf=freq[index];width=peak_widths(smooth,[index],rel_height=.5)[0][0]*fs/n
            band=np.abs(freq-mf)<=max(10,width/2)
            amp=np.sqrt(power[band].sum());fraction=power[band].sum()/max(power.sum(),EPS)
            snr=power[band].sum()/max(noise_psd[band].sum(),EPS)
        else:mf=width=amp=fraction=snr=0
        put(f'mode{j+1}_frequency_hz',mf);put(f'mode{j+1}_width_hz',width)
        put(f'mode{j+1}_band_rms',amp,1);put(f'mode{j+1}_power_fraction',fraction);put(f'mode{j+1}_snr',snr)
    for low,high in [(0,20),(20,60),(60,120),(120,200),(200,320),(320,501)]:
        b=(freq>=low)&(freq<high);bandpower=power[b].sum()
        put(f'band{low}_{high}_rms',np.sqrt(bandpower),1)
        put(f'band{low}_{high}_fraction',bandpower/max(power.sum(),EPS))
        put(f'band{low}_{high}_snr',bandpower/max(noise_psd[b].sum(),EPS))
    for low,high in [(60,120),(120,200),(200,320)]:
        b=(freq>=low)&(freq<high)
        for channel in range(5):
            put(f'ch{channel+11}_fraction{low}_{high}',psd[b,channel].sum()/max(psd[:,channel].sum(),EPS))
    # Cross-channel coherence/phase: no transverse-lag speed inference.
    Z,ns=frame_fft(ev,min(128,n),max(1,round(.032*fs)))
    hz=np.fft.rfftfreq(ns,1/fs);auto=np.mean(np.abs(Z)**2,axis=0)
    for ca,cb in PAIR_INDEX:
        cross=np.mean(Z[:,:,ca]*np.conj(Z[:,:,cb]),axis=0)
        coh=np.minimum(np.abs(cross)**2/np.maximum(auto[:,ca]*auto[:,cb],EPS),1)
        name=f'pair{ca+11}_{cb+11}'
        for low,high in [(20,80),(80,200),(200,450)]:
            band=(hz>=low)&(hz<high);w=np.sqrt(auto[band,ca]*auto[band,cb])
            put(f'{name}_coherence{low}_{high}',np.sum(w*coh[band])/max(w.sum(),EPS))
        index=np.argmin(np.abs(hz-fundamental));phase=np.angle(cross[index])
        put(name+'_mode_phase_cos',np.cos(phase));put(name+'_mode_phase_sin',np.sin(phase))
    # Time-frequency concentration across three declared scales.
    for ms in [32,64,128]:
        Z,ns=frame_fft(ev,round(ms/1000*fs),max(1,round(ms/4000*fs)))
        pp=np.sum(np.abs(Z)**2,axis=2);timepower=pp.sum(axis=1);total=max(timepower.sum(),EPS)
        share=timepower/total;fq=np.fft.rfftfreq(ns,1/fs)
        cent=(pp@fq)/np.maximum(timepower,EPS)
        put(f'tf{ms}ms_time_entropy',-np.sum(share*np.log(np.maximum(share,EPS)))/max(np.log(len(share)),1))
        put(f'tf{ms}ms_max_frame_share',share.max())
        put(f'tf{ms}ms_centroid_mean',np.dot(share,cent))
        put(f'tf{ms}ms_centroid_sd',np.sqrt(np.dot(share,(cent-np.dot(share,cent))**2)))
    # A conditional ring-down proxy; negative decay and poor fits are retained.
    peak_global=lo+chosen[-1];a=peak_global+round(.025*fs);b=min(len(x),peak_global+round(.175*fs))
    ts=np.arange(max(0,b-a))/fs;tail=pooled[a:b]
    edge_env=np.r_[pooled[:max(1,lo-guard)],pooled[min(len(pooled)-1,hi+guard):]]
    level=np.median(edge_env);good=tail>max(1.25*level,.03*e.max())
    rate=r2=zeta=0;valid=np.sum(good)>=max(10,round(.025*fs))
    if valid:
        tt=ts[good];yy=np.log(tail[good]/max(e.max(),EPS));slope,intercept=np.polyfit(tt,yy,1)
        resid=yy-(slope*tt+intercept);r2=max(0,1-np.sum(resid**2)/max(np.sum((yy-yy.mean())**2),EPS))
        rate=-slope;zeta=rate/(2*np.pi*max(fundamental,1))
    put('ringdown_decay_per_s',rate);put('ringdown_fit_r2',r2)
    put('ringdown_damping_proxy',zeta);put('ringdown_valid',valid)
    put('ringdown_positive_decay',valid and rate>0);put('ringdown_points',np.sum(good))
    put('post_event_env_fraction',pooled[hi:].sum()/max(pooled.sum(),EPS))
    return f,degrees


def extract_one(args):
    row,dataset,fs,mv=args;path=dataset/'01_原始振动'/str(row.file)
    data=path.read_bytes();raw=pd.read_csv(io.BytesIO(data),usecols=CHANNELS)[CHANNELS].to_numpy(float)
    f,degrees=features_from_array(raw,row.i0_local,row.i1_local,float(row.speed_kmh),int(row.n_axle),fs,mv)
    return {'ts':row.ts,**f},degrees,hashlib.sha256(data).hexdigest()


def main():
    workspace=Path(__file__).resolve().parents[2]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=workspace/'WIM数据集_2026-08-04'/'WIM数据集_2026-08-04')
    ap.add_argument('--output',type=Path,default=workspace/'v2'/'data'/'advanced_features.csv')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--chunk-size',type=int,default=200)
    ap.add_argument('--sample-rate',type=float,default=1000.);ap.add_argument('--mv-per-g',type=float,default=1350.)
    ap.add_argument('--limit',type=int,default=None);args=ap.parse_args()
    if min(args.workers,args.chunk_size,args.sample_rate,args.mv_per_g)<=0:ap.error('Positive parameters required')
    index=pd.read_csv(args.dataset/'02_标签与温度'/'vib_index.csv',usecols=['ts','file','i0_local','i1_local'])
    assisted=pd.read_csv(args.dataset/'02_标签与温度'/'labels.csv',usecols=['ts','speed_kmh','n_axle'])
    index=index.merge(assisted,on='ts',how='left',validate='one_to_one').sort_values('ts').reset_index(drop=True)
    if index.isna().any().any():raise ValueError('Missing required metadata; every indexed event needs speed and axle count')
    if args.limit:index=index.head(args.limit)
    if not len(index):raise ValueError('Empty input dataset')
    args.output.parent.mkdir(parents=True,exist_ok=True);start=time.time();completed=0;hashes={};degrees=None
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for offset in range(0,len(index),args.chunk_size):
            chunk=index.iloc[offset:offset+args.chunk_size]
            jobs=[(row,args.dataset,args.sample_rate,args.mv_per_g) for row in chunk.itertuples(index=False)]
            records=[]
            for record,digest_degrees,digest in executor.map(extract_one,jobs):
                if degrees is None:degrees=digest_degrees
                elif degrees!=digest_degrees:raise ValueError('Inconsistent feature contract')
                records.append(record);hashes[record['ts']]=digest
            frame=pd.DataFrame(records)
            assert np.isfinite(frame.drop(columns='ts').to_numpy()).all()
            frame.to_csv(args.output,index=False,mode='w' if offset==0 else 'a',header=offset==0)
            completed+=len(frame);print(f'{completed}/{len(index)} events, {time.time()-start:.1f}s',flush=True)
    manifest=dict(complete=True,feature_version=VERSION,n_events=completed,n_features=len(degrees or {}),
        homogeneity_degrees=degrees,fs_hz=args.sample_rate,mv_per_g=args.mv_per_g,
        target_columns_read=[],assisted_columns_read=['ts','speed_kmh','n_axle'],
        runtime_seconds=time.time()-start,workers=args.workers,chunk_size=args.chunk_size,
        versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),waveform_sha256=hashes,
        limitations=['Supplied crop uses upstream WIM assistance','Selected peaks are response groups, not validated axle detections','Modal bandwidth and ringdown decay are descriptive proxies, not calibrated damping','Common-scaling degrees presume numerical floors remain inactive except invariant zero placeholders'])
    args.output.with_suffix('.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'COMPLETE: {completed} events x {len(degrees or {})} features -> {args.output}',flush=True)


if __name__=='__main__':main()
