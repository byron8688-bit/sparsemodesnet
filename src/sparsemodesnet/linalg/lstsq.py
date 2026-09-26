import numpy as np
import torch

def lstsq_l2(A, B, reg_magnitude=1e-6):
    """
    An efficient l2-penalized linear least-squares solver with a 
    constrant regularization parameter. Given the constant regularization
    parameter we can efficiently apply the regularization to the SVD-based
    least-squares solve. Note that this works for numpy arrays. Use the 
    torch version to work internally in the NN model.

    Parameters
    ---------- 
    :A: The feature matrix of the least-squares
    :B: The target or left-hand side matrix of least-squares
    :reg_magnitude: l2-penalty regularization parameter
    """
    phi, sigma, psi_t = np.linalg.svd(A, full_matrices=False)
    sinv = sigma / (sigma**2 + reg_magnitude**2)
    x = psi_t.T * sinv @ (phi.T @ B)
    B_estimate = A @ x
    resid = np.linalg.norm(B - B_estimate)
    return x, resid

def _svd_with_fallback(A):
    """SVD with fallbacks for ill-conditioned matrices.

    torch.linalg.svd uses LAPACK's divide-and-conquer driver (gesdd),
    which can fail to converge on ill-conditioned inputs (LinAlgError,
    "error code: 1"). Fall back to (1) a float64 retry, then (2) SciPy's
    QR-iteration driver (gesvd), which is slower but far more robust.
    Results are cast back to the input dtype/device.
    """
    try:
        return torch.linalg.svd(A, full_matrices=False)
    except torch.linalg.LinAlgError:
        pass
    if A.dtype != torch.float64:
        try:
            U, s, Vt = torch.linalg.svd(
                A.to(torch.float64), full_matrices=False)
            return U.to(A.dtype), s.to(A.dtype), Vt.to(A.dtype)
        except torch.linalg.LinAlgError:
            pass
    from scipy.linalg import svd as scipy_svd
    U, s, Vt = scipy_svd(A.detach().cpu().numpy().astype(np.float64),
                         full_matrices=False, lapack_driver='gesvd')
    return (torch.from_numpy(U).to(dtype=A.dtype, device=A.device),
            torch.from_numpy(s).to(dtype=A.dtype, device=A.device),
            torch.from_numpy(Vt).to(dtype=A.dtype, device=A.device))

def lstsq_l2_torch(A, B, reg_magnitude=1e-6):
    """
    `lstsq_l2` implementation in torch. The SVD falls back to more robust
    drivers if LAPACK's default fails on an ill-conditioned matrix.
    """
    U, sigma, Vt = _svd_with_fallback(A)
    sinv = sigma / (sigma**2 + reg_magnitude**2)
    
    # Handle both 1D and 2D B cases
    if B.dim() == 1:
        # B is 1D: shape (m,)
        UTB = U.T @ B  # shape (min(m,n),)
        x = Vt.T @ (sinv * UTB)  # shape (n,)
    else:
        # B is 2D: shape (m, k)
        UTB = U.T @ B  # shape (min(m,n), k)
        x = Vt.T @ (sinv.unsqueeze(-1) * UTB)  # shape (n, k)
    
    # Compute residual
    B_estimate = A @ x
    resid = torch.linalg.norm(B - B_estimate)
    
    return x, resid