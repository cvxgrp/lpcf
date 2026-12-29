"""
Testing PCF class of LPCF.

M. Schaller, A. Bemporad, March 23, 2025
"""

import pytest
import numpy as np
import cvxpy as cp
import jax
import jax.numpy as jnp
import scipy.sparse as sp
from lpcf.pcf import PCF
from lpcf.config import ACTIVATIONS


def test_pcf_initialization():
    """Test initialization of PCF class"""
    pcf = PCF()
    assert pcf.act_jax == ACTIVATIONS['relu'].jax
    assert pcf.act_cvxpy == ACTIVATIONS['relu'].cvxpy
    assert pcf.act_psi_jax == ACTIVATIONS['relu'].jax
    assert pcf.act_psi_cvxpy == ACTIVATIONS['relu'].cvxpy
    assert pcf.nonneg == False
    assert pcf.monotonicity == None
    assert pcf.quadratic == False
    assert pcf.quadratic_r == None
    assert pcf.classification == False
    assert pcf.force_argmin == False
    
    pcf = PCF(widths=[3, 2, 4], widths_psi=[2, 4, 3], activation='logistic', nonneg=True, increasing=True, quadratic=True)
    assert pcf.widths == [3, 2, 4]
    assert pcf.widths_psi == [2, 4, 3]
    assert pcf.act_jax == ACTIVATIONS['logistic'].jax
    assert pcf.act_cvxpy == ACTIVATIONS['logistic'].cvxpy
    assert pcf.act_psi_jax == ACTIVATIONS['logistic'].jax
    assert pcf.act_psi_cvxpy == ACTIVATIONS['logistic'].cvxpy
    assert pcf.nonneg == True
    assert pcf.monotonicity == 1
    assert pcf.quadratic == True
    assert pcf.quadratic_r == None
    assert pcf.classification == False
    assert pcf.force_argmin == False
    
def test_pcf_fit():
    """Test fit method of PCF class"""
    pcf = PCF()
    
    N = 100
    d, n, p = 2, 3, 2
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    with pytest.raises(ValueError):
        pcf.fit(Y, X, Theta, warm_start=True)
    
    result = pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    assert pcf.cache is not None
    assert result.keys() == {'time', 'R2', 'Accuracy', 'msg', 'lambda'}
    
def test_pcf_predict():
    """Test predict method of PCF class"""
    pcf = PCF()
    
    N = 100
    d, n, p = 2, 2, 2
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    
    Yhat = pcf.predict(X, Theta)
    assert Yhat.shape == (N, d)
    
    pcf = PCF()
    
    N = 100
    d, n, p = 1, 3, 2
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    
    Yhat = pcf.predict(X, Theta)
    assert Yhat.shape == (N, d)
    
    pcf = PCF()
    
    N = 100
    d, n, p = 2, 1, 1
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    
    Yhat = pcf.predict(X, Theta)
    assert Yhat.shape == (N, d)
    
def test_pcf_tocvxpy():
    """Test tocvxpy method of PCF class"""
    pcf = PCF()
    
    N = 100
    d, n, p = 1, 3, 2
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    
    x = cp.Variable((n, 1))
    theta = cp.Variable((p, 1))
    expr = pcf.tocvxpy(x, theta)
    assert expr.is_dcp()
    
def test_pcf_tojax():
    """Test tojax method of PCF class"""
    pcf = PCF()
    
    N = 100
    d, n, p = 1, 3, 2
    np.random.seed(0)
    Y = np.random.randn(N, d)
    X = np.random.randn(N, n)
    Theta = np.random.randn(N, p)
    
    pcf.fit(Y, X, Theta, adam_epochs=20, lbfgs_epochs=200)
    
    f = pcf.tojax()
    Yhat = f(X, Theta)
    assert Yhat.shape == (N, d)
    
X_SPARSITY = (np.array([5, 0, 1, 2, 3, 4, 4]), np.array([4, 0, 1, 2, 3, 4, 0]))
THETA_SPARSITY = (np.array([3, 0, 1, 2]), np.array([0, 1, 2, 3]))

def _sparse_data(N=200):
    """Generate data with sparse variables of shape (6, 5) and parameters of shape (4, 4)"""
    np.random.seed(0)
    X, Theta = np.zeros((N, 6, 5)), np.zeros((N, 4, 4))
    X[(slice(None), *X_SPARSITY)] = np.random.uniform(-1, 1, (N, 7))
    Theta[(slice(None), *THETA_SPARSITY)] = np.random.uniform(0.5, 1.5, (N, 4))
    weights = np.arange(1, 8)
    Y = Theta[(slice(None), *THETA_SPARSITY)].sum(axis=1) * (X[(slice(None), *X_SPARSITY)]**2 @ weights)
    return Y, X, Theta

@pytest.mark.parametrize('kwargs', [
    {},
    {'activation': 'logistic', 'increasing': True},
    {'quadratic': True, 'nonneg': True},
    {'quadratic': True, 'quadratic_r': 2}
])
def test_pcf_sparse(kwargs):
    """Test that all exports agree for sparse variables and parameters"""
    Y, X, Theta = _sparse_data()
    pcf = PCF(widths=[5, 5], widths_psi=[5], x_sparsity=X_SPARSITY, theta_sparsity=THETA_SPARSITY, **kwargs)
    pcf.fit(Y, X, Theta, seeds=0, adam_epochs=20, lbfgs_epochs=100)
    assert pcf.n == 7 and pcf.p == 4
    
    # pattern of CVXPY objects may be given in different order
    x = cp.Variable((6, 5), sparsity=tuple(i[::-1] for i in X_SPARSITY))
    theta = cp.Parameter((4, 4), sparsity=THETA_SPARSITY)
    expr = pcf.tocvxpy(x, theta)
    assert expr.is_dcp()
    prob = cp.Problem(cp.Minimize(cp.sum(expr) + cp.sum_squares(x - 0.3)))
    f = pcf.tojax()
    for i in range(3):
        theta.value_sparse = sp.coo_array((Theta[i][THETA_SPARSITY], THETA_SPARSITY), shape=(4, 4))
        prob.solve(solver='CLARABEL', warm_start=False)
        assert prob.status == 'optimal'
        x_value = x.value_sparse.toarray()[None]
        expected = pcf.predict(x_value, Theta[[i]])
        assert np.allclose(expr.value, expected)
        assert np.allclose(f(x_value, Theta[[i]]), expected)
        assert np.allclose(jax.jit(f)(x_value, Theta[[i]]), expected)
    
def test_pcf_sparse_equals_nonzeros():
    """Test that sparsity is equivalent to fitting to the nonzeros, for all data formats"""
    Y, X, Theta = _sparse_data()
    Xnz, Thetanz = X[(slice(None), *X_SPARSITY)], Theta[(slice(None), *THETA_SPARSITY)]
    order_x, order_theta = np.lexsort(X_SPARSITY[::-1]), np.lexsort(THETA_SPARSITY[::-1])
    fit_args = dict(seeds=0, adam_epochs=20, lbfgs_epochs=50)
    arch = dict(widths=[5, 5], widths_psi=[5])
    
    pcf = PCF(**arch)
    pcf.fit(Y, Xnz[:, order_x], Thetanz[:, order_theta], **fit_args)
    expected = pcf.predict(Xnz[:, order_x], Thetanz[:, order_theta])
    
    formats = [(X, Theta), (Xnz, Thetanz), ([sp.csr_array(x) for x in X], [sp.coo_array(t) for t in Theta])]
    for X_, Theta_ in formats:
        pcf = PCF(x_sparsity=X_SPARSITY, theta_sparsity=THETA_SPARSITY, **arch)
        pcf.fit(Y, X_, Theta_, **fit_args)
        assert np.allclose(pcf.predict(X_, Theta_), expected)
        assert np.allclose(pcf.predict(X, Theta), expected)
    
def test_pcf_sparse_mismatch():
    """Test that CVXPY objects must have exactly the same shapes and sparsity patterns"""
    Y, X, Theta = _sparse_data(50)
    fit_args = dict(seeds=0, adam_epochs=5, lbfgs_epochs=5)
    x, theta = cp.Variable((6, 5), sparsity=X_SPARSITY), cp.Parameter((4, 4), sparsity=THETA_SPARSITY)
    fewer = tuple(i[:-1] for i in X_SPARSITY)
    more = tuple(np.append(i, 1 - k) for k, i in enumerate(X_SPARSITY))
    moved = tuple(np.append(i[:-1], 1 - k) for k, i in enumerate(X_SPARSITY))
    
    pcf = PCF(widths=[3], widths_psi=[3], x_sparsity=X_SPARSITY, theta_sparsity=THETA_SPARSITY)
    pcf.fit(Y, X, Theta, **fit_args)
    pcf.tocvxpy(x, theta)
    for x_bad in [
        cp.Variable((6, 5), sparsity=fewer),
        cp.Variable((6, 5), sparsity=more),
        cp.Variable((6, 5), sparsity=moved),
        cp.Variable((7, 5), sparsity=X_SPARSITY),
        cp.Variable((6, 5)),
        cp.Variable((7, 1))
    ]:
        with pytest.raises(ValueError):
            pcf.tocvxpy(x_bad, theta)
    for theta_bad in [cp.Parameter((4, 4), sparsity=([0], [0])), cp.Parameter((4, 4)), cp.Parameter((4, 1))]:
        with pytest.raises(ValueError):
            pcf.tocvxpy(x, theta_bad)
    
    # sparse CVXPY objects need sparse PCF
    pcf = PCF(widths=[3], widths_psi=[3])
    pcf.fit(Y, X[:, :, 0], Theta[:, :, 0], **fit_args)
    x, theta = cp.Variable((6, 1)), cp.Parameter((4, 1))
    pcf.tocvxpy(x, theta)
    with pytest.raises(ValueError):
        pcf.tocvxpy(cp.Variable((6, 1), sparsity=([0], [0])), theta)
    with pytest.raises(ValueError):
        pcf.tocvxpy(x, cp.Parameter((4, 1), sparsity=([0], [0])))
    
def test_pcf_sparse_only_variable():
    """Test sparse variable with dense parameter"""
    Y, X, Theta = _sparse_data()
    Theta = Theta[(slice(None), *THETA_SPARSITY)]
    pcf = PCF(widths=[5], widths_psi=[5], x_sparsity=X_SPARSITY)
    pcf.fit(Y, X, Theta, seeds=0, adam_epochs=20, lbfgs_epochs=50)
    x, theta = cp.Variable((6, 5), sparsity=X_SPARSITY), cp.Parameter((4, 1), value=Theta[0].reshape(-1, 1))
    expr = pcf.tocvxpy(x, theta)
    cp.Problem(cp.Minimize(cp.sum(expr) + cp.sum_squares(x - 0.3))).solve(solver='CLARABEL')
    assert np.allclose(expr.value, pcf.predict(x.value_sparse.toarray()[None], Theta[[0]]))
    
def test_pcf_sparse_argmin():
    """Test that argmin function operates on full matrices"""
    Y, X, Theta = _sparse_data()
    pcf = PCF(widths=[5], widths_psi=[5], activation='logistic',
              x_sparsity=X_SPARSITY, theta_sparsity=THETA_SPARSITY)
    
    def g(theta):
        assert theta.shape == (4, 4)
        return jnp.zeros((6, 5)).at[5, 4].set(theta[3, 0])
    
    pcf.argmin(g)
    pcf.fit(Y, X, Theta, seeds=0, adam_epochs=100, lbfgs_epochs=500)
    f = pcf.tojax()
    grad = jax.grad(lambda x, theta: f(x[None], theta[None])[0, 0])
    assert np.abs(grad(g(Theta[0]), Theta[0])).max() < 0.05
    
def test_pcf_refit():
    """Test fitting the same PCF again, to data with different dimensions"""
    np.random.seed(0)
    pcf = PCF(quadratic=True)
    for n in [3, 3, 4]:
        Y, X, Theta = np.random.randn(50, 1), np.random.randn(50, n), np.random.randn(50, 2)
        pcf.fit(Y, X, Theta, seeds=0, adam_epochs=5, lbfgs_epochs=5, warm_start=False)
        assert len(pcf.section_V) == 3 and len(pcf.section_quadratic) == 1
        assert pcf.predict(X, Theta).shape == (50, 1)
