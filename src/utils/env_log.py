import json
import platform
import shutil
from pathlib import Path
import matplotlib
import mne
import numpy
import pandas
import pyriemann
import scipy
import sklearn
import torch


def save_environment_info(out_path: str = "results/environment.json") -> dict:
    disk = shutil.disk_usage(".")
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "mne": mne.__version__,
        "pyriemann": pyriemann.__version__,
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
    }
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(json.dumps(save_environment_info(), indent=2))
