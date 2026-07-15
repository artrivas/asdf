"""
Fixed checkpoint downloader for GenieRedux (neurips branch).

Why this file exists instead of just running `python download_models.py`:
The repo's own `download_models.py` has NO `if __name__ == "__main__":` guard --
it calls download_model(...) three times as top-level module code. That's fine
if you run it directly (`python download_models.py`), but it means the file
CANNOT be safely imported (e.g. `from download_models import download_model`)
without triggering all three downloads as a side effect, including the ~1.6GB
unguided GenieRedux (Dynamics+LAM) checkpoint that GenieRedux-G does not need.

This script only downloads the two files GenieRedux-G actually needs:
  - Tokenizer:        GenieRedux_Tokenizer_CoinRun_100mln_v1.0  (~1.2 GB)
  - GenieRedux-G:      GenieRedux_Guided_CoinRun_80mln_v1.0      (~0.9 GB)

It intentionally SKIPS GenieRedux_CoinRun_250mln_v1.0 (the unguided
Dynamics+LAM variant) -- that one is for the other, non-guided model and is
not needed here.

Run from the repo root (same directory as the real download_models.py):
    python download_checkpoints.py
"""

import os
from huggingface_hub import hf_hub_download


def download_model(model_name: str, target_dpath: str = "checkpoints") -> str:
    repo_id = "INSAIT-Institute/GenieRedux"
    filename = f"{model_name}.pt"
    save_dpath = f"{target_dpath}/{model_name}"
    os.makedirs(save_dpath, exist_ok=True)

    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=save_dpath)

    os.rename(f"{save_dpath}/{filename}", f"{save_dpath}/model.pt")
    final_path = f"{save_dpath}/model.pt"
    print(f"File downloaded to: {final_path}")
    return final_path


if __name__ == "__main__":
    tok = download_model("GenieRedux_Tokenizer_CoinRun_100mln_v1.0")
    guided = download_model("GenieRedux_Guided_CoinRun_80mln_v1.0")
    print("\nDone. Use these paths with benchmark_gpu.py / interactive_demo.py:")
    print(f"  --tokenizer-ckpt {tok}")
    print(f"  --guided-ckpt {guided}")
