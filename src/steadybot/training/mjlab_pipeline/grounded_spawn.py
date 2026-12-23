"""Place the lowest wheel on a horizontal floor using the sampled joint pose."""

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul


class WheelKinematics:
    def __init__(self, model, device):
        root = model.body("robot/base").id
        wheels = [model.geom(f"robot/{side}_wheel_geom").id for side in ("left", "right")]
        chains = []
        for geom in wheels:
            chain = []
            body = model.geom_bodyid[geom]
            while body != root:
                if body == 0 or model.body_jntnum[body] != 1:
                    raise ValueError("Expected an articulated wheel below robot/base")
                chain.append(body)
                body = model.body_parentid[body]
            chains.append(chain[::-1])
        bodies = np.asarray(chains).T
        joints = model.body_jntadr[bodies]
        if not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Wheel chains require hinge joints")

        def constant(values):
            return torch.as_tensor(np.array(values), dtype=torch.float32, device=device)

        self.qadr = torch.as_tensor(model.jnt_qposadr[joints], device=device, dtype=torch.long)
        self.reference = constant(model.qpos0[model.jnt_qposadr[joints]])
        self.offset = constant(model.body_pos[bodies])
        self.rotation = constant(model.body_quat[bodies])
        self.anchor = constant(model.jnt_pos[joints])
        self.axis = constant(model.jnt_axis[joints])
        self.center = constant(model.geom_pos[wheels])
        self.orientation = constant(model.geom_quat[wheels])
        self.radius = constant(model.geom_size[wheels, 0])
        self.half_width = constant(model.geom_size[wheels, 1])

    def lowest_point(self, qpos, world_ids, root_quat):
        angles = qpos[world_ids[:, None, None], self.qadr] - self.reference
        if not angles.is_cuda or torch.is_grad_enabled():
            return self._lowest_point(angles, root_quat)
        # A fixed scratch batch lets resets of different sizes replay the same kinematics.
        count = len(world_ids)
        if not hasattr(self, "_angles"):
            self._angles = angles.new_zeros((qpos.shape[0], *angles.shape[1:]))
            self._roots = root_quat.new_zeros((qpos.shape[0], 4))
            self._graph = None
            return self._lowest_point(angles, root_quat)
        self._angles[:count].copy_(angles)
        self._roots[:count].copy_(root_quat)
        if self._graph is None:
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(angles.device), torch.cuda.graph(self._graph):
                self._lowest = self._lowest_point(self._angles, self._roots)
        self._graph.replay()
        return self._lowest[:count].clone()

    def recovery_floor(self, qpos, ids, root_quat, radius):
        angles = qpos[ids[:, None, None], self.qadr] - self.reference
        return self._lowest_point(angles, root_quat, radius)

    def _lowest_point(self, angles, root_quat, knee_radius=None):
        half = angles.unsqueeze(-1) * 0.5
        hinge = torch.cat((half.cos(), self.axis * half.sin()), dim=-1)
        rotation = root_quat[:, None, :].expand(-1, 2, -1).contiguous()
        center = torch.zeros_like(rotation[..., 1:])
        for i in range(len(self.offset)):
            offset = self.offset[i].expand_as(center)
            center = center + quat_apply(rotation, offset)
            rotation = quat_mul(rotation, self.rotation[i].expand_as(rotation))
            anchor = self.anchor[i].expand_as(center)
            center = center + quat_apply(rotation, anchor - quat_apply(hinge[:, i], anchor))
            rotation = quat_mul(rotation, hinge[:, i])
            if knee_radius is not None and i == len(self.offset) - 2:
                knee = center[..., 2] - knee_radius
        center = center + quat_apply(rotation, self.center.expand_as(center))
        rotation = quat_mul(rotation, self.orientation.expand_as(rotation))
        # Vertical projection of a cylinder's axis and circular cross section.
        axis_z = 1 - 2 * rotation[..., 1:3].square().sum(-1)
        extent = self.radius * (1 - axis_z.square()).clamp_min(0).sqrt() + self.half_width * axis_z.abs()
        bottom = center[..., 2] - extent
        if knee_radius is not None:
            bottom = torch.minimum(bottom, knee)
        return bottom.amin(dim=1)
