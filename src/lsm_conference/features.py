"""Exact integrals of the filtered spike state over true-duration windows."""
import numpy as np


class FilterAccumulator:
    def __init__(self,n:int,duration_s:float,tau_r_s:float,windows:int):
        if n<1 or windows<1 or not np.isfinite([duration_s,tau_r_s]).all() or min(duration_s,tau_r_s)<=0:
            raise ValueError('positive feature dimensions and times required')
        self.duration=duration_s; self.tau=tau_r_s
        self.edges=np.linspace(0,duration_s,windows+1)
        self.z=np.zeros(n); self.area=np.zeros((windows,n)); self.time=0.

    def advance(self,end_s:float,spikes:np.ndarray)->None:
        if not np.isfinite(end_s) or end_s<self.time or spikes.shape!=self.z.shape:
            raise ValueError('invalid feature time or spike shape')
        if not np.isfinite(spikes).all() or np.any(spikes<0):
            raise ValueError('invalid spike counts')
        stop=min(end_s,self.duration)
        if self.time<self.duration:
            for b,(lo,hi) in enumerate(zip(self.edges[:-1],self.edges[1:])):
                a=max(lo,self.time); c=min(hi,stop)
                if c>a:
                    self.area[b]+=self.tau*np.exp(-(a-self.time)/self.tau)*(-np.expm1(-(c-a)/self.tau))*self.z
            self.z*=np.exp(-(stop-self.time)/self.tau)
        self.time=stop
        if end_s<self.duration:
            self.z+=spikes

    def features(self)->np.ndarray:
        if self.time<self.duration:
            self.advance(self.duration,np.zeros_like(self.z))
        return (self.area/np.diff(self.edges)[:,None]).ravel().copy()


def pool_spikes(times_s:np.ndarray,spikes:np.ndarray,duration_s:float,
                tau_r_s:float,windows:int)->np.ndarray:
    if times_s.ndim!=1 or spikes.ndim!=2 or len(times_s)!=len(spikes):
        raise ValueError('invalid trace shapes')
    acc=FilterAccumulator(spikes.shape[1],duration_s,tau_r_s,windows)
    for t,s in zip(times_s,spikes):acc.advance(float(t),s)
    return acc.features()


def input_features(sample,n_channels:int,tau_r_s:float,windows:int,terminal:bool=False)->np.ndarray:
    from .events import relative_times
    times=relative_times(sample);order=np.argsort(times,kind='stable')
    acc=FilterAccumulator(n_channels,sample.duration_s,tau_r_s,windows)
    for i in order:
        spikes=np.zeros(n_channels);spikes[sample.channels[i]]=1
        acc.advance(float(times[i]),spikes)
    features=acc.features()
    return acc.z.copy() if terminal else features
