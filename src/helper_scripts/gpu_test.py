import subprocess
import sys


def run_nvidia_smi() -> None:
    print("== nvidia-smi ==")
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            check=True,
            capture_output=True,
            text=True,
        )
        print(result.stdout.strip())
    except FileNotFoundError:
        print("nvidia-smi not found on PATH.")
    except subprocess.CalledProcessError as exc:
        print("nvidia-smi failed:")
        print(exc.stdout.strip())
        print(exc.stderr.strip())


def run_torch_checks() -> None:
    print("\n== torch CUDA checks ==")
    try:
        import torch  # type: ignore
    except Exception as exc:
        print(f"Failed to import torch: {exc}")
        return

    print("torch version:", torch.__version__)
    print("torch cuda:", torch.version.cuda)
    print("cuda available:", torch.cuda.is_available())
    print("device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device name:", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    run_nvidia_smi()
    run_torch_checks()
