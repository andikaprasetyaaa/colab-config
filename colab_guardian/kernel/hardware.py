"""Hardware & CUDA/TPU/CPU detection with pre-flight health probes."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HardwareProfile:
    """Detailed snapshot of the currently attached runtime hardware."""

    accelerator_type: str  # GPU | TPU | CPU
    device_name: str  # e.g., "Tesla T4", "NVIDIA L4", "NVIDIA A100-SXM4-40GB", "CPU"
    tier_tag: str  # A100 | L4 | V100 | T4 | GPU_OTHER | TPU | CPU
    gpu_count: int = 0
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    cuda_available: bool = False
    cuda_version: Optional[str] = None
    driver_version: Optional[str] = None
    cuda_healthy: bool = False
    bf16_supported: bool = False
    fp16_supported: bool = False
    cpu_cores: int = 1
    ram_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    health_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HardwareDetector:
    """Probes live GPU/TPU/CPU capabilities and verifies CUDA driver health."""

    @staticmethod
    def classify_gpu_tier(device_name: str) -> str:
        upper = device_name.upper()
        for tag in ("H100", "A100", "L4", "V100", "P100", "T4", "RTX", "GTX"):
            if tag in upper:
                return tag
        return "GPU_OTHER" if upper and upper != "CPU" else "CPU"

    @staticmethod
    def _query_nvidia_smi() -> Optional[Dict[str, Any]]:
        if not shutil.which("nvidia-smi"):
            return None
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            first = [p.strip() for p in lines[0].split(",")]
            if len(first) < 4:
                return None
            return {
                "gpu_count": len(lines),
                "device_name": first[0],
                "vram_total_gb": round(float(first[1]) / 1024.0, 2),
                "vram_free_gb": round(float(first[2]) / 1024.0, 2),
                "driver_version": first[3],
            }
        except Exception:
            return None

    @staticmethod
    def _get_ram_total_gb() -> float:
        try:
            import psutil  # type: ignore

            return round(psutil.virtual_memory().total / (1024**3), 2)
        except Exception:
            pass
        # Linux /proc/meminfo fallback
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024**2), 2)
        except Exception:
            pass
        return 0.0

    @staticmethod
    def _get_disk_free_gb(path: str = ".") -> float:
        try:
            usage = shutil.disk_usage(path)
            return round(usage.free / (1024**3), 2)
        except Exception:
            return 0.0

    @classmethod
    def detect(cls, run_cuda_smoke_test: bool = True) -> HardwareProfile:
        """Detect hardware accelerator and perform optional CUDA driver smoke test."""
        warnings: List[str] = []
        cpu_cores = os.cpu_count() or 1
        ram_total_gb = cls._get_ram_total_gb()
        disk_free_gb = cls._get_disk_free_gb("/content" if os.path.exists("/content") else ".")

        # 1. Check TPU environment
        if os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME"):
            return HardwareProfile(
                accelerator_type="TPU",
                device_name=os.environ.get("TPU_NAME", "Google Cloud TPU"),
                tier_tag="TPU",
                bf16_supported=True,
                fp16_supported=False,
                cpu_cores=cpu_cores,
                ram_total_gb=ram_total_gb,
                disk_free_gb=disk_free_gb,
                health_warnings=warnings,
            )

        # 2. Check PyTorch CUDA + nvidia-smi
        smi = cls._query_nvidia_smi()
        torch_cuda = False
        cuda_version: Optional[str] = None
        device_name = smi["device_name"] if smi else platform.processor() or "CPU"
        gpu_count = smi["gpu_count"] if smi else 0
        vram_total_gb = smi["vram_total_gb"] if smi else 0.0
        vram_free_gb = smi["vram_free_gb"] if smi else 0.0
        driver_version = smi["driver_version"] if smi else None
        cuda_healthy = False
        bf16_supported = False
        fp16_supported = False

        try:
            import torch  # type: ignore

            cuda_version = getattr(torch.version, "cuda", None)
            torch_cuda = bool(torch.cuda.is_available())
            if torch_cuda:
                gpu_count = torch.cuda.device_count()
                props = torch.cuda.get_device_properties(0)
                device_name = props.name
                vram_total_gb = round(props.total_memory / (1024**3), 2)
                try:
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    vram_free_gb = round(free_b / (1024**3), 2)
                    vram_total_gb = round(total_b / (1024**3), 2)
                except Exception:
                    pass
                major = getattr(props, "major", 0)
                bf16_supported = bool(major >= 8)
                fp16_supported = bool(major >= 6)

                if run_cuda_smoke_test:
                    try:
                        probe = torch.zeros(1, device="cuda")
                        _ = (probe + 1).item()
                        del probe
                        cuda_healthy = True
                    except Exception as exc:
                        cuda_healthy = False
                        warnings.append(
                            f"CUDA smoke test failed ({type(exc).__name__}: {exc}). "
                            "Driver/context may be corrupted; consider Runtime -> Factory reset runtime."
                        )
                else:
                    cuda_healthy = True
            elif smi is not None:
                warnings.append(
                    "nvidia-smi found a GPU, but torch.cuda.is_available() is False. "
                    "Likely PyTorch CPU-only wheel or CUDA version mismatch."
                )
        except ImportError:
            if smi is not None:
                cuda_healthy = True
                fp16_supported = True
                bf16_supported = any(t in device_name.upper() for t in ("A100", "L4", "H100"))
        except Exception as exc:
            warnings.append(f"Hardware detection exception: {type(exc).__name__}: {exc}")

        if torch_cuda or smi is not None:
            tier_tag = cls.classify_gpu_tier(device_name)
            return HardwareProfile(
                accelerator_type="GPU",
                device_name=device_name,
                tier_tag=tier_tag,
                gpu_count=max(1, gpu_count),
                vram_total_gb=vram_total_gb,
                vram_free_gb=vram_free_gb,
                cuda_available=torch_cuda,
                cuda_version=cuda_version,
                driver_version=driver_version,
                cuda_healthy=cuda_healthy,
                bf16_supported=bf16_supported,
                fp16_supported=fp16_supported,
                cpu_cores=cpu_cores,
                ram_total_gb=ram_total_gb,
                disk_free_gb=disk_free_gb,
                health_warnings=warnings,
            )

        return HardwareProfile(
            accelerator_type="CPU",
            device_name=device_name or "CPU",
            tier_tag="CPU",
            gpu_count=0,
            cpu_cores=cpu_cores,
            ram_total_gb=ram_total_gb,
            disk_free_gb=disk_free_gb,
            health_warnings=warnings,
        )
