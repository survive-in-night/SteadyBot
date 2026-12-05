"""Native Windows CUDA/MuJoCo-Warp installation check."""

from __future__ import annotations

import json
import os
import subprocess


def main() -> None:
    if os.name != "nt":
        raise RuntimeError("this check must run in native Windows Python")

    import mujoco
    import mujoco_warp as mjwarp
    import torch
    import warp as wp

    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot access CUDA; CPU fallback is disabled"
        )
    wp.init()
    device = wp.get_device("cuda:0")
    if not device.is_cuda:
        raise RuntimeError("NVIDIA Warp did not expose cuda:0")

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.002"/>
          <worldbody>
            <geom type="plane" size="2 2 .1"/>
            <body pos="0 0 .3"><freejoint/><geom type="sphere" size=".05"/></body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    with wp.ScopedDevice(device):
        warp_model = mjwarp.put_model(model)
        warp_data = mjwarp.put_data(
            model, data, nworld=64, nconmax=16, njmax=64
        )
        mjwarp.step(warp_model, warp_data)
        shared = wp.zeros(8, dtype=wp.float32, device=device)
        torch_view = wp.to_torch(shared)
        torch_view.add_(1.0)
        wp.synchronize_device(device)
        if not torch.all(torch_view == 1.0):
            raise RuntimeError("Warp/PyTorch CUDA tensor interop failed")

    memory = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(json.dumps({
        "platform": "windows",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "warp_device": str(device),
        "independent_worlds_stepped": int(warp_data.nworld),
        "nvidia_smi": memory,
    }, indent=2))


if __name__ == "__main__":
    main()
