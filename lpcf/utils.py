"""
Utility functions for fitting a parametric convex function to data
and exporting it to cvxpy etc.

M. Schaller, A. Bemporad, March 19, 2025
"""

import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
from jax_sysid.utils import compute_scores
from dataclasses import dataclass
from typing import Callable
import warnings


@dataclass
class Activation:
    jax: Callable
    cvxpy: Callable
    convex_increasing: bool
    
    
@dataclass
class MakePositive:
    jax: Callable
    cvxpy: Callable


@dataclass
class Ind:
    start: int = 0
    end: int = 0


@dataclass
class WeightInd:
    w: Ind
    v: Ind
    o: Ind


@dataclass
class Section:
    start: int = 0
    end: int = 0
    shape: tuple = (0, 0)
    

class SparsityPattern:
    """Known sparsity pattern (rows, cols) of a matrix variable or parameter.
    
    Converts between full matrices and vectors of their nonzeros (in row-major order),
    which are what the networks operate on. With sparsity=None, everything is passed
    through unchanged.
    """
    
    def __init__(self, sparsity=None):
        self.idx, self.order, self.nnz = None, None, None
        self.shape = None  # populated when fitting to full matrices
        if sparsity is None:
            return
        
        if len(sparsity) != 2:
            raise ValueError('Sparsity pattern must be a tuple (rows, cols).')
        rows, cols = (np.atleast_1d(np.asarray(i)) for i in sparsity)
        if rows.ndim != 1 or rows.shape != cols.shape or rows.size == 0:
            raise ValueError('Row and column indices must be nonempty vectors of equal length.')
        if not all(np.issubdtype(i.dtype, np.integer) and i.min() >= 0 for i in (rows, cols)):
            raise ValueError('Row and column indices must be nonnegative integers.')
        if len(set(zip(rows.tolist(), cols.tolist()))) < rows.size:
            raise ValueError('Sparsity pattern contains duplicate entries.')
        
        self.order = np.lexsort((cols, rows))  # from order given by user to row-major order
        self.idx = (rows[self.order], cols[self.order])
        self.nnz = rows.size
    
    
    def _check_shape(self, shape, set_shape=False):
        """Check that shape (a, b) of a full matrix is compatible with the pattern, optionally store it"""
        if not set_shape and self.shape is not None and tuple(shape) != self.shape:
            raise ValueError(f'Expected matrix of shape {self.shape}, got {tuple(shape)}.')
        if len(shape) != 2 or any(i.max() >= s for i, s in zip(self.idx, shape)):
            raise ValueError(f'Shape {tuple(shape)} is incompatible with the sparsity pattern.')
        if set_shape:
            self.shape = tuple(shape)
    
    
    def gather(self, Z, set_shape=False):
        """Turn data of shape (N, a, b), list of N scipy.sparse matrices of shape (a, b),
        or nonzeros of shape (N, nnz) in order given by user, into array of shape (N, nnz)"""
        
        if self.idx is None:
            return Z
        if sp.issparse(Z):
            raise ValueError('Pass sparse data as a list with one sparse matrix per sample.')
        if isinstance(Z, (list, tuple)):
            if len(Z) > 0 and all(sp.issparse(z) for z in Z):
                self._check_shape(Z[0].shape, set_shape)
                return np.stack([self._gather_scipy(z) for z in Z])
            Z = np.asarray(Z)
        
        if Z.ndim < 3:  # nonzeros only
            if Z.ndim == 0 or Z.shape[-1] != self.nnz:
                raise ValueError(f'Expected shape (N, a, b) or (N, {self.nnz}), got {Z.shape}.')
            if not set_shape and Z.shape == self.shape:
                warnings.warn(f'Interpreting array of shape {Z.shape} as {Z.shape[0]} samples of nonzeros.'
                              f' For a single matrix, use shape {(1, *Z.shape)}.')
            return Z[..., self.order]
        
        self._check_shape(Z.shape[1:], set_shape)
        out = Z[:, self.idx[0], self.idx[1]]
        if not isinstance(Z, jax.core.Tracer) and np.count_nonzero(Z) != np.count_nonzero(out):
            raise ValueError('Data has nonzeros outside of the sparsity pattern.')
        return out
    
    
    def _gather_scipy(self, z):
        """Extract nonzeros from a single scipy.sparse matrix, without making it dense"""
        self._check_shape(z.shape)
        z = z.tocsr().tocoo()  # sums duplicates
        keep = z.data != 0
        key = z.row[keep].astype(np.int64) * z.shape[1] + z.col[keep]
        key_pattern = self.idx[0].astype(np.int64) * z.shape[1] + self.idx[1]
        pos = np.minimum(np.searchsorted(key_pattern, key), self.nnz - 1)
        if (key_pattern[pos] != key).any():
            raise ValueError('Data has nonzeros outside of the sparsity pattern.')
        out = np.zeros(self.nnz)
        out[pos] = z.data[keep]
        return out
    
    
    def gather_single(self, z):
        """Extract nonzeros from a single dense matrix of shape (a, b), in JAX"""
        if self.idx is None:
            return z
        self._check_shape(z.shape)
        return z[self.idx]
    
    
    def scatter(self, z):
        """Turn nonzeros of shape (nnz,) into a dense matrix of shape (a, b), in JAX"""
        if self.idx is None:
            return z
        if self.shape is None:
            raise ValueError('Matrix shape is unknown. Fit to full matrices instead of nonzeros only.')
        return jnp.zeros(self.shape, dtype=z.dtype).at[self.idx].set(z)
    
    
    def _check_cvxpy(self, expr, name):
        """Check that a CVXPY object has exactly the same sparsity pattern"""
        sparse_idx = getattr(expr, 'sparse_idx', None)
        if self.idx is None:
            if sparse_idx is not None:
                raise ValueError(f'CVXPY object {name} is sparse, but the PCF was constructed'
                                 f' without {name}_sparsity.')
            return
        
        if sparse_idx is None:
            raise ValueError(f'CVXPY object {name} is not sparse, but the PCF was constructed with'
                             f' {name}_sparsity. Specify sparsity=... when creating {name}.')
        self._check_shape(expr.shape)
        rows, cols = sparse_idx
        order = np.lexsort((cols, rows))
        if len(rows) != self.nnz or (rows[order] != self.idx[0]).any() or (cols[order] != self.idx[1]).any():
            raise ValueError(f'Sparsity pattern of CVXPY object {name} differs from {name}_sparsity.')
    
    
    def gather_cvxpy(self, x):
        """Extract nonzeros from a CVXPY variable, as an expression of shape (nnz, 1)"""
        self._check_cvxpy(x, 'x')
        if self.idx is None:
            return x
        return x[self.idx].reshape((-1, 1), order='F')
    
    
    def cvxpy_value_getter(self, theta):
        """Return function that evaluates the nonzeros of a CVXPY parameter, with shape (nnz, 1)"""
        self._check_cvxpy(theta, 'theta')
        if self.idx is None:
            return lambda: theta.value
        
        def value():
            val = theta.value_sparse
            return val.data[np.lexsort((val.col, val.row))].reshape(-1, 1)
        return value


def _rand(m, n):
    """Compute a ramdom array of shape (m, n) and entries in [-0.5, 0.5]"""
    return np.random.rand(m, n) - 0.5


def _unsqueeze(x):
    """If array has shape (n,), turn into array of shape (n, 1)"""
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def _map_matmul(A, b):
    """Map matrix multiplication with JAX"""
    
    return jax.vmap(jnp.matmul)(A, b)


def _append_section(section, offset, shape, size=None):
    """Add section in psi output p, such that p[start:end].reshape(shape)
    is a matrix or vector in main network; returns offset for next section"""
    
    if size is None:
        size = np.prod(shape)
    section.append(Section(start=offset, end=offset+size, shape=shape))
    return offset+size


def _compute_r2(Y, Yhat, return_msg=False):
    """Compute R2 score for true outputs Y and predicted outputs Yhat"""
    r2, _, msg = compute_scores(Y, Yhat, None, None, fit='R2')
    r2 = np.mean(r2)
    if return_msg:
        return r2, msg
    else:
        return r2


def _compute_acc(Y, Yhat, return_msg=False):
    """Compute accuracy for true labls Y and predicted labels Yhat"""
    acc, _, msg = compute_scores(Y==-1, Yhat<=0, None, None, fit='Accuracy')
    acc = np.mean(acc)
    if return_msg:
        return acc, msg
    else:
        return acc


def _extract_activations(activation_registry, activation, activation_psi):
    """Extract activation functions from activation and activation_psi options"""
    
    # check that main activation is convex and increasing
    activation = activation.lower()
    if not activation_registry[activation].convex_increasing:
        raise ValueError('Activation function for variable network must'
                            'be convex and increasing.')
        
    # if not specified, make psi activation equal to main activation
    if activation_psi is None:
        activation_psi = activation
    else:
        activation_psi = activation_psi.lower()
    
    # extract main activations
    act_jax = activation_registry[activation].jax
    act_cvxpy = activation_registry[activation].cvxpy
    
    # extract psi activations
    act_psi_jax = activation_registry[activation_psi].jax
    act_psi_cvxpy = activation_registry[activation_psi].cvxpy
    
    return act_jax, act_cvxpy, act_psi_jax, act_psi_cvxpy


def _extract_monotonicity(increasing, decreasing):
    """Extract monotonicity multiplier from increasing/decreasing options"""
    
    if increasing and decreasing:
        warnings.warn("\033[1mFunction enforced to be both increasing and decreasing.\033[0m")
        return 0
    elif increasing:
        return 1
    elif decreasing:
        return -1
    else:
        return None
