import numpy as np
from typing import Tuple


def calculate_pose_plane_zhang(
    points_2d: np.ndarray,   # (N,2)
    points_3d: np.ndarray,   # (N,3) but planar (z=0)
    K: np.ndarray            # (3,3)
) -> Tuple[np.ndarray, np.ndarray]:
    # force t flip (board orientation hack)
    FORCE_T_FLIP = False

    pts2 = np.asarray(points_2d, dtype=float).reshape(-1, 2)
    pts3 = np.asarray(points_3d, dtype=float).reshape(-1, 3)

    if pts2.shape[0] < 4:
        return np.eye(3), np.zeros((3, 1))

    X = pts3[:, 0]
    Y = pts3[:, 1]
    u = pts2[:, 0]
    v = pts2[:, 1]

    # --- DLT homography: s [u v 1]^T = H [X Y 1]^T ---
    A = np.zeros((2 * len(X), 9), dtype=float)

    A[0::2, 0] = -X
    A[0::2, 1] = -Y
    A[0::2, 2] = -1
    A[0::2, 6] = u * X
    A[0::2, 7] = u * Y
    A[0::2, 8] = u

    A[1::2, 3] = -X
    A[1::2, 4] = -Y
    A[1::2, 5] = -1
    A[1::2, 6] = v * X
    A[1::2, 7] = v * Y
    A[1::2, 8] = v

    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if H[2, 2] < 0:
        H = -H

    # --- Zhang pose from homography ---
    K_inv = np.linalg.inv(K)
    B = K_inv @ H

    b1 = B[:, 0]
    b2 = B[:, 1]
    b3 = B[:, 2]

    n1 = np.linalg.norm(b1)
    n2 = np.linalg.norm(b2)
    if n1 < 1e-12 or n2 < 1e-12:
        return np.eye(3), np.zeros((3, 1))

    lam = 1.0 / ((n1 + n2) * 0.5)

    r1 = lam * b1
    r2 = lam * b2
    r3 = np.cross(r1, r2)

    R_approx = np.stack([r1, r2, r3], axis=1)

    # project to nearest rotation matrix
    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt

    t = (lam * b3).reshape(3, 1)

    # fix handedness + sign ambiguity (scale of H is arbitrary)
    if np.linalg.det(R) < 0:
        R = -R
        t = -t
    if t[2, 0] < 0:
        R = -R
        t = -t

    # flip is added because the pritned board is deferent than the one we hade in the description
    if FORCE_T_FLIP:
        t = -t

    return R, t
