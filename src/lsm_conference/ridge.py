"""Normalised positive-penalty ridge with an unpenalised intercept (spec 13.4)."""
import numpy as np


def fit_scaler(x:np.ndarray)->tuple[np.ndarray,np.ndarray]:
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('finite nonempty feature matrix required')
    mu=x.mean(0); scale=x.std(0)
    # UNVERIFIED engineering guard: N-MNIST plan section 6; do not amplify near-silent columns.
    return mu,np.where(scale>1e-8,scale,1.)


def fit_ridge(x:np.ndarray,y:np.ndarray,lam:float,n_classes:int)->tuple[np.ndarray,np.ndarray]:
    if x.ndim!=2 or x.shape[0]==0 or x.shape[1]==0 or not np.isfinite(x).all():
        raise ValueError('finite nonempty feature matrix required')
    if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer):
        raise ValueError('integer label vector required')
    if n_classes<2 or np.any(y<0) or np.any(y>=n_classes):
        raise ValueError('label outside class schema')
    if not np.isfinite(lam) or lam<=0:
        raise ValueError('positive finite lambda required')
    target=np.eye(n_classes)[y]
    mx=x.mean(0); my=target.mean(0)
    xc=x-mx; yc=target-my
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    w=(vt.T*(s/(s*s+len(x)*lam)))@(u.T@yc)
    return w,my-mx@w


def fit_ridge_path(x:np.ndarray,y:np.ndarray,lambdas,n_classes:int)->list[tuple[np.ndarray,np.ndarray]]:
    """One eigendecomposition for argmin ||XW+b-Y||²/n + lambda*||W||².

    X:(n,d), Y:(n,K); centering leaves b unpenalized. Factor the smaller
    of Xc.T@Xc and Xc@Xc.T, preserving the scalar SVD fit's n*lambda penalty.
    """
    from scipy.linalg import eigh
    x=np.asarray(x,dtype=np.float64);grid=np.asarray(lambdas,dtype=float)
    if x.ndim!=2 or min(x.shape)==0 or not np.isfinite(x).all():
        raise ValueError('finite nonempty feature matrix required')
    if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer):
        raise ValueError('integer label vector required')
    if n_classes<2 or np.any(y<0) or np.any(y>=n_classes):
        raise ValueError('label outside class schema')
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or np.any(grid<=0):
        raise ValueError('positive finite lambda grid required')
    target=np.eye(n_classes)[y];mx=x.mean(0);my=target.mean(0)
    xc=x-mx;yc=target-my;dual=len(x)<x.shape[1]
    gram=xc@xc.T if dual else xc.T@xc
    values,vectors=eigh(gram,check_finite=True);values=np.maximum(values,0.)
    projection=vectors.T@(yc if dual else xc.T@yc)
    basis=xc.T@vectors if dual else vectors
    result=[]
    for lam in grid:
        w=basis@(projection/(values[:,None]+len(x)*lam))
        result.append((w,my-mx@w))
    return result


def predict_ridge(x:np.ndarray,w:np.ndarray,b:np.ndarray)->np.ndarray:
    if x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[0] or b.shape!=(w.shape[1],):
        raise ValueError('readout shape mismatch')
    if not all(np.isfinite(a).all() for a in (x,w,b)):
        raise ValueError('nonfinite readout')
    return np.argmax(x@w+b,axis=1)
