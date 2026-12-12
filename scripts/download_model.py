"""Download the local GGUF model and the benchmark datasets."""
import os
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mascg import data  # noqa: E402

dest = os.path.dirname(os.environ.get(
    "MASCG_GGUF", "/root/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"))
os.makedirs(dest, exist_ok=True)
print(hf_hub_download("Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
                      "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", local_dir=dest))
data.download()
print("datasets saved to", data.DATA_DIR)
