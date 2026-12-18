"""Data augmentation for recorded clips, so you do not have to record every
variation yourself (left/right hand, tilt, distance, camera noise, speed).

It works on the saved (30, 78) arrays: the 63 stored numbers are the 21 hand
points (wrist at the origin, scaled by hand size), so we can change the points
and rebuild the 15 joint angles from them.  Only TRAINING clips are augmented;
test clips always stay real.

  mirror     flips left <-> right hand (about half of the copies)
  rotation   small tilt of the hand / camera angle
  stretch    small change of hand proportions and perspective
  time warp  slightly faster or slower movement, shifted start and end
  noise      jitter of the landmarks; a hand FAR from the camera is tracked
             less precisely, so this also imitates distance

Hand size is already divided out in the features, so near and far mostly
differ by tracking noise, which the noise step covers.
"""
import numpy as np

import common as c

_JA = np.array([j[0] for j in c.JOINTS])
_JB = np.array([j[1] for j in c.JOINTS])
_JC = np.array([j[2] for j in c.JOINTS])


def to_points(X):
    """(..., 78) -> (..., 21, 3): the stored, normalised hand points."""
    return X[..., :63].reshape(X.shape[:-1] + (21, 3))


def batch_features(P):
    """(..., 21, 3) points -> (..., 78) features. Same maths as
    common.extract_features, for many frames at once."""
    p = P - P[..., :1, :]
    p = p / (np.linalg.norm(p[..., 9, :], axis=-1)[..., None, None] + 1e-6)
    u = p[..., _JA, :] - p[..., _JB, :]
    v = p[..., _JC, :] - p[..., _JB, :]
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1)
                             * np.linalg.norm(v, axis=-1) + 1e-6)
    angles = np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi
    return np.concatenate([p.reshape(p.shape[:-2] + (63,)), angles],
                          axis=-1).astype(np.float32)


def _rotation(rng, max_xy, max_z):
    ax, ay, az = np.deg2rad(rng.uniform(-1, 1, 3) * [max_xy, max_xy, max_z])
    cx, sx, cy, sy, cz, sz = (np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay),
                              np.cos(az), np.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def augment_clip(clip, rng, mirror_prob=0.5, max_tilt=10.0, max_roll=15.0,
                 stretch=0.08, max_noise=0.03, max_crop=3):
    """clip: (T, 78) -> a new random variation, shape (T, 78)."""
    P = to_points(clip).astype(np.float64)                  # (T, 21, 3)
    T = len(P)
    if rng.random() < mirror_prob:                          # other hand
        P = P * np.array([-1.0, 1.0, 1.0])
    P = P @ _rotation(rng, max_tilt, max_roll).T            # tilt (same for the clip)
    P = P * rng.uniform(1 - stretch, 1 + stretch, 3)        # proportions / perspective
    a = int(rng.integers(0, max_crop + 1))                  # speed + shifted start/end
    b = T - 1 - int(rng.integers(0, max_crop + 1))
    pos = np.linspace(a, b, T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None, None]
    P = P[lo] * (1 - w) + P[hi] * w
    P = P + rng.normal(0.0, rng.uniform(0.003, max_noise), P.shape)   # tracking jitter
    return batch_features(P)


def augment_clips(X, y, copies, seed=0, **kwargs):
    """Return the real clips plus `copies` random variations of each.
    X: (N, T, 78), y: (N,)  ->  ((N*(copies+1), T, 78), (N*(copies+1),))"""
    if copies <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    out_x, out_y = [X], [y]
    for _ in range(copies):
        out_x.append(np.stack([augment_clip(clip, rng, **kwargs) for clip in X]))
        out_y.append(y)
    return np.concatenate(out_x), np.concatenate(out_y)
