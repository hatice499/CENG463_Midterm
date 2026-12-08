"""Write a hardware/software summary of this machine to results/environment.txt.

Usage (from the project root, with the virtual environment active):
    python src/env_info.py
"""
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib",
            "jinja2", "ipykernel", "nbclient", "nbformat"]


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def hardware():
    if sys.platform == "darwin":
        cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
        physical = sh(["sysctl", "-n", "hw.physicalcpu"])
        mem = sh(["sysctl", "-n", "hw.memsize"])
        ram_gb = int(mem) / 2**30 if mem else float("nan")
        os_name = f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    else:
        cpu = platform.processor() or platform.machine()
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        physical = ""
        ram_gb = float("nan")
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    ram_gb = int(line.split()[1]) / 2**20
                    break
        except OSError:
            pass
        os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return cpu, physical, os.cpu_count(), ram_gb, os_name


def main():
    cpu, physical, logical, ram_gb, os_name = hardware()
    lines = ["Computing environment",
             "=====================",
             f"Operating system : {os_name}",
             f"CPU              : {cpu}",
             f"CPU cores        : {physical or '?'} physical, {logical} logical",
             f"RAM              : {ram_gb:.1f} GB",
             f"Python           : {platform.python_version()} ({sys.executable})",
             "",
             "Package versions",
             "----------------"]
    for p in PACKAGES:
        try:
            lines.append(f"{p:<16} {md.version(p)}")
        except md.PackageNotFoundError:
            lines.append(f"{p:<16} not installed")
    text = "\n".join(lines)
    out = ROOT / "results" / "environment.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(text)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
