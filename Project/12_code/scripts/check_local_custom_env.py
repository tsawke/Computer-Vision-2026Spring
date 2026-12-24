import json
from pathlib import Path
import shutil
import subprocess
import sys


def command_version(command, args=("--version",), candidates=()):
    exe = shutil.which(command)
    if exe is None:
        for candidate in candidates:
            path = Path(candidate)
            if path.is_file():
                exe = str(path)
                break
    if exe is None:
        return {"present": False, "path": None, "version": None}
    try:
        result = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        version = (result.stdout or result.stderr).splitlines()[0] if (result.stdout or result.stderr) else ""
    except Exception as exc:  # pragma: no cover - environment-specific
        version = f"version probe failed: {exc}"
    return {"present": True, "path": exe, "version": version}


def cv2_status():
    try:
        import cv2
    except Exception as exc:
        return {"present": False, "error": str(exc)}
    return {"present": True, "version": getattr(cv2, "__version__", None)}


def torch_status():
    try:
        import torch
    except Exception as exc:
        return {"present": False, "error": str(exc)}

    payload = {
        "present": True,
        "version": getattr(torch, "__version__", None),
        "cuda_build": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        payload["device_name"] = torch.cuda.get_device_name(0)
        payload["device_capability"] = list(torch.cuda.get_device_capability(0))
        payload["memory_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return payload


def main():
    project_root = Path(__file__).resolve().parents[2]
    conda_prefix = Path(sys.prefix)
    colmap_candidate = project_root / "work_local" / "tools" / "colmap-4.0.4-nocuda" / "bin" / "colmap.exe"
    nvcc_candidate = conda_prefix / "Library" / "bin" / "nvcc.exe"
    cl_candidates = sorted(Path("C:/VSBT/VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe"))
    tools = {
        "git": command_version("git", ("--version",)),
        "ffmpeg": command_version("ffmpeg", ("-version",)),
        "colmap": command_version("colmap", ("--help",), candidates=(colmap_candidate,)),
        "nvcc": command_version("nvcc", ("--version",), candidates=(nvcc_candidate,)),
        "cl": command_version("cl", (), candidates=cl_candidates[-1:] if cl_candidates else ()),
        "nvidia-smi": command_version("nvidia-smi", ("--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv")),
    }
    cv2 = cv2_status()
    torch = torch_status()

    blockers = []
    if not tools["git"]["present"]:
        blockers.append("git is missing")
    if not tools["ffmpeg"]["present"] and not cv2["present"]:
        blockers.append("both ffmpeg and OpenCV are missing; frame extraction cannot run locally")
    if not tools["colmap"]["present"]:
        blockers.append("COLMAP is missing; local SfM cannot run, use server fallback or install COLMAP")
    if not torch.get("cuda_available"):
        blockers.append("PyTorch CUDA is not available in the current Python environment")
    elif torch.get("device_capability", [0, 0])[0] < 8:
        blockers.append("GPU capability is unexpectedly old for the local 5070 Ti route")
    if not tools["nvcc"]["present"]:
        blockers.append("nvcc is missing; CUDA extensions cannot compile locally")
    if not tools["cl"]["present"]:
        blockers.append("MSVC cl.exe is missing; CUDA extensions cannot compile locally on Windows")

    payload = {
        "python": sys.executable,
        "tools": tools,
        "opencv": cv2,
        "torch": torch,
        "blockers": blockers,
        "local_ready_for_capture_prep": tools["git"]["present"] and (tools["ffmpeg"]["present"] or cv2["present"]),
        "local_ready_for_colmap": tools["colmap"]["present"],
        "local_ready_for_training": (
            tools["nvcc"]["present"] and tools["cl"]["present"] and bool(torch.get("cuda_available"))
        ),
        "recommendation": "local_preprocess_then_server_fallback" if blockers else "local_route_ready",
    }
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if not blockers else 1)


if __name__ == "__main__":
    main()
