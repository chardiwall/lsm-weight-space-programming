import numpy as np
import pytest
from lsm_conference.ridge import fit_ridge, predict_ridge, fit_scaler


def test_zero_design_unpenalized_intercept():
    w,b=fit_ridge(np.zeros((4,2)),np.array([0,1,0,1]),.1,2)
    np.testing.assert_allclose(w,0)
    np.testing.assert_allclose(b,[.5,.5])


@pytest.mark.parametrize('shape',[(8,3),(3,8),(4,4)])
def test_matches_dual_normalized_objective(shape):
    rng=np.random.default_rng(7); x=rng.normal(size=shape); x[:,-1]=x[:,0]
    y=np.arange(len(x))%2; lam=.17
    w,b=fit_ridge(x,y,lam,2)
    xc=x-x.mean(0); target=np.eye(2)[y]; yc=target-target.mean(0)
    expected=xc.T@np.linalg.solve(xc@xc.T+len(x)*lam*np.eye(len(x)),yc)
    np.testing.assert_allclose(w,expected,atol=1e-12)
    np.testing.assert_allclose(x@w+b,xc@expected+target.mean(0),atol=1e-12)
    assert predict_ridge(x,w,b).shape==(len(x),)


def test_invalid_lambda_and_training_scaler():
    with pytest.raises(ValueError):fit_ridge(np.ones((2,2)),np.array([0,1]),0,2)
    mu,scale=fit_scaler(np.array([[1.,3.],[1.,5.]]))
    np.testing.assert_array_equal(mu,[1,4]); np.testing.assert_array_equal(scale,[1,1])


@pytest.mark.parametrize('shape',[(12,4),(4,12),(5,5)])
def test_ridge_path_matches_independent_scalar_svd_for_every_penalty(shape):
    from lsm_conference.ridge import fit_ridge_path
    rng=np.random.default_rng(53);x=rng.normal(size=shape);x[:,-1]=x[:,0]
    y=np.arange(len(x))%3;lambdas=[1e-6,.01,1.,10.]
    path=fit_ridge_path(x,y,lambdas,3)
    assert len(path)==len(lambdas)
    for (w,b),lam in zip(path,lambdas):
        expected=fit_ridge(x,y,lam,3)
        np.testing.assert_allclose(w,expected[0],rtol=1e-8,atol=1e-9)
        np.testing.assert_allclose(b,expected[1],rtol=1e-8,atol=1e-9)


def test_ridge_path_factorizes_once_and_preserves_penalty_order(monkeypatch):
    import scipy.linalg
    from lsm_conference.ridge import fit_ridge_path
    original=scipy.linalg.eigh;calls=[]
    def tracked(*args,**kwargs):
        calls.append(args[0].shape);return original(*args,**kwargs)
    monkeypatch.setattr(scipy.linalg,'eigh',tracked)
    x=np.arange(24,dtype=float).reshape(6,4);y=np.arange(6)%2
    path=fit_ridge_path(x,y,[1.,.01,1.],2)
    assert calls==[(4,4)]
    np.testing.assert_array_equal(path[0][0],path[2][0])


def test_near_silent_training_columns_are_left_unamplified():
    x=np.array([[0.,1.],[1e-30,3.],[0.,5.]])
    _,scale=fit_scaler(x)
    assert scale[0]==1. and scale[1]>1.


@pytest.mark.parametrize('lambdas',[[],[0.],[-1.],[np.inf],[np.nan],[[.1]]])
def test_ridge_path_rejects_invalid_penalty_grids(lambdas):
    from lsm_conference.ridge import fit_ridge_path
    with pytest.raises(ValueError):fit_ridge_path(np.ones((3,2)),np.array([0,1,0]),lambdas,2)
