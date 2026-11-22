"""Discover NVIDIA graphics configuration and probe each simulator GPU."""

import json
import os
import re
import subprocess
from pathlib import Path


def bind_simulator_device():
    """Bind RoboTwin's legacy Engine scenes to this process's visible CUDA device."""
    import sapien

    def create_scene(_engine, config=None):
        sapien.physx.set_scene_config(config if config is not None else sapien.SceneConfig())
        device = sapien.Device("cuda:0")
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])

    sapien.Engine.create_scene = create_scene


def _pci(value):
    match = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value)
    return tuple(int(part, 16) for part in match.groups()) if match else None


def _simulator_library(python):
    output = subprocess.check_output(
        [python, "-c", "import pathlib, sapien; print(pathlib.Path(sapien.__file__).parent / 'vulkan_library')"],
        text=True,
    )
    return Path(output.strip().splitlines()[-1])


def preflight_renderer(gpus, *, python, icd_candidates=None, egl_candidates=None, run=subprocess.run):
    if not gpus:
        raise ValueError("renderer preflight needs at least one visible GPU")
    if icd_candidates is None or egl_candidates is None:
        library = _simulator_library(python)
        if icd_candidates is None:
            icd_candidates = [os.environ.get("ROBOTWIN_VK_ICD_FILENAMES", ""),
                              library / "nvidia_icd.json", "/etc/vulkan/icd.d/nvidia_icd.json",
                              "/usr/share/vulkan/icd.d/nvidia_icd.json"]
        if egl_candidates is None:
            egl_candidates = [library / "10_nvidia.json",
                              "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
                              "/etc/glvnd/egl_vendor.d/10_nvidia.json"]
    environment = dict(os.environ)
    for candidate in egl_candidates:
        if candidate and Path(candidate).is_file():
            environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(candidate)
            break
    command = [python, "-c",
               "import json,sapien; "
               "from evaluation.simulation.runners.renderer import bind_simulator_device; "
               "bind_simulator_device(); r=sapien.SapienRenderer(); e=sapien.Engine(); "
               "e.set_renderer(r); s=e.create_scene(); "
               "print(json.dumps({'cuda':sapien.Device('cuda:0').pci_string,"
               "'render':s.render_system.device.pci_string}))"]
    failures = []

    def probe(gpu, icd):
        trial = {**environment, "CUDA_VISIBLE_DEVICES": str(gpu),
                 "VK_ICD_FILENAMES": str(icd), "VK_DRIVER_FILES": str(icd)}
        result = run(command, env=trial, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     text=True, timeout=120)
        devices = json.loads(result.stdout.strip().splitlines()[-1])
        assigned = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=pci.bus_id",
                        "--format=csv,noheader"], env=environment, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10).stdout.strip()
        if _pci(devices["cuda"]) is None or _pci(devices["cuda"]) != _pci(devices["render"]) or (
                _pci(devices["cuda"]) != _pci(assigned)):
            raise RuntimeError(f"CUDA/Vulkan device mismatch: {devices}")

    selected = None
    for candidate in icd_candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            probe(gpus[0], candidate)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, KeyError, IndexError) as error:
            failures.append(f"{candidate}: {error}")
        else:
            selected = str(candidate)
            break
    if selected is None:
        raise RuntimeError(f"Vulkan renderer preflight failed on GPU {gpus[0]}: {failures}")
    for gpu in gpus[1:]:
        try:
            probe(gpu, selected)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, KeyError, IndexError) as error:
            raise RuntimeError(f"Vulkan renderer preflight failed on GPU {gpu}: {error}") from error
    environment.update(VK_ICD_FILENAMES=selected, VK_DRIVER_FILES=selected)
    return environment
