"""Object and camera moving along trajectories.

World frame: x right, y down, z forward (the camera frame at zero rotation),
in model units (mm). Time is in seconds.

The camera looks along its direction of travel: its optical axis (camera z)
is the unit tangent of the camera trajectory, so the image plane is normal
to the path. Roll is fixed by keeping camera x horizontal (perpendicular to
the world "down" vector), so camera y points as far down as it can. An
optional fixed mount rotation (for example a few degrees of downward pitch)
is applied on top, in the camera's own axes.
"""

from __future__ import annotations

import numpy as np

from step_projection import rotation_matrix


def path(x, y, z):
    """Trajectory t -> (3,) built from three components.

    Each component is a function of t or a constant, for example
    ``path(lambda t: 0.1 * v * t, 0.0, lambda t: v * t)``.
    """
    comps = [c if callable(c) else (lambda t, c=float(c): c) for c in (x, y, z)]
    return lambda t: np.array([float(f(t)) for f in comps])


def _as_path(p):
    if callable(p):
        return lambda t: np.asarray(p(t), float)
    if len(p) == 3:
        return path(*p)
    raise TypeError("a trajectory is a function t -> (x, y, z) or a triple of components")


class Scene:
    """Pose of a moving object as seen by a camera moving along a path.

    Parameters
    ----------
    object_path, camera_path
        Trajectories: a function t -> (x, y, z) or a triple of components
        (functions of t or constants), see ``path``.
    object_rot_deg : (rx, ry, rz) or function t -> (rx, ry, rz)
        Object orientation in the world frame, intrinsic X-Y'-Z'' degrees.
    down : 3-vector
        World "down" direction, used to fix the camera's roll.
    mount_rot_deg : (rx, ry, rz)
        Fixed camera rotation relative to the path-aligned frame, intrinsic
        X-Y'-Z'' degrees in camera axes. For example (-2, 0, 0) pitches the
        camera 2 degrees down (toward +y, which points down).
    dt : float
        Time step for the central difference that gives the camera's
        direction of travel.
    rest_direction : 3-vector
        Direction the camera looks while it is not moving (speed below
        ``min_speed``, in model units per second).
    """

    def __init__(self, object_path, camera_path, object_rot_deg=(0, 0, 0), *, down=(0, 1, 0),
                 mount_rot_deg=(0, 0, 0), dt=1e-3, rest_direction=(0, 0, 1), min_speed=1e-3):
        self.object_path = _as_path(object_path)
        self.camera_path = _as_path(camera_path)
        rot = object_rot_deg
        self._object_rot = rot if callable(rot) else (lambda t, r=tuple(rot): r)
        self.down = np.asarray(down, float) / np.linalg.norm(down)
        self.R_mount = rotation_matrix(*mount_rot_deg)
        self.dt = float(dt)
        self.rest_direction = np.asarray(rest_direction, float) / np.linalg.norm(rest_direction)
        self.min_speed = float(min_speed)

    def camera_direction(self, t):
        """Unit direction of travel of the camera at time t (world frame)."""
        h = 0.5 * self.dt
        vel = (self.camera_path(t + h) - self.camera_path(t - h)) / self.dt
        speed = np.linalg.norm(vel)
        return vel / speed if speed >= self.min_speed else self.rest_direction

    def camera_rotation(self, t):
        """R_c with columns = camera x, y, z axes in the world frame."""
        z = self.camera_direction(t)
        x = np.cross(self.down, z)
        n = np.linalg.norm(x)
        if n < 1e-9:
            raise ValueError(f"camera moves along the 'down' direction at t={t}; roll is undefined")
        x /= n
        y = np.cross(z, x)
        return np.column_stack([x, y, z]) @ self.R_mount

    def pose_at(self, t):
        """Object pose in the camera frame at time t, as (R, t) for the renderer."""
        R_c = self.camera_rotation(t)
        R_o = rotation_matrix(*self._object_rot(t))
        return R_c.T @ R_o, R_c.T @ (self.object_path(t) - self.camera_path(t))

    __call__ = pose_at
