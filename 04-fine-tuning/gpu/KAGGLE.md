# GPU day on a free Kaggle T4

The repo is private, so the folder goes to Kaggle as a private dataset instead of `git clone`.
Lessons from Week 2: interactive sessions die when the browser disconnects, so the real run
is a **commit** (Save & Run All). `/kaggle/working` is the saved output and holds at most
20 GB, which is why the two venvs (~10 GB) are created in `/tmp` (`VENV_DIR=/tmp`).

## 1. Upload the code (laptop + browser)

```bash
bash gpu/make_kaggle_bundle.sh      # -> kaggle-upload/fine-tuning.zip (~1 MB, tracked files only)
```

kaggle.com → Datasets → New Dataset → drop `fine-tuning.zip` → title `fine-tuning`,
visibility **Private** → Create. To update it later, use New Version on the same dataset.

## 2. Notebook settings

New Notebook → Add Input → your `fine-tuning` dataset.
Settings: Accelerator **GPU T4 x2** (or T4; P100 is too old for vLLM), Internet **on**.
Optional, only to push the adapter to the Hub: Add-ons → Secrets → `HF_TOKEN`
(write token), attached to this notebook. The token never goes into a cell or git.

## 3. Cells

Cell 1 (optional, only with the HF secret):

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_REPO"] = "<hf-user>/listings-lora"   # created as a private repo
```

Cell 2 (the run; `SMOKE=1` first, see below):

```bash
%%bash
set -eo pipefail
SRC=$(dirname "$(dirname "$(find /kaggle/input -path '*gpu/run_gpu_day.sh' | head -1)")")
rm -rf /kaggle/working/ft && cp -r "$SRC" /kaggle/working/ft && cd /kaggle/working/ft
export VENV_DIR=/tmp HF_HUB_DISABLE_XET=1 MPLBACKEND=Agg
SMOKE=1 bash gpu/run_gpu_day.sh 2>&1 | tee /kaggle/working/run.log
```

## 4. Order

1. **Smoke test, interactive** (Run All in the open notebook, ~15-20 min): install, 10
   QLoRA steps, vLLM with the adapter, 4 evals on 5 listings each, `gpu-day-smoke.tgz`.
   This is the first time 4-bit training and `--enable-lora` run, so bugs show up here
   cheaply. If it fails, copy the last 50 lines of `run.log`.
2. **Full run, commit**: remove `SMOKE=1 ` from cell 2 → Save Version → **Save & Run All
   (Commit)**. Expected: setup ~10 min, training ~1-1.5 h (3,000 examples × 2 epochs),
   vLLM start ~3 min, 4 × 200 evals ~15 min, merge ~5 min. The browser can be closed.
3. When the version is done: open it → Output → download
   `ft/gpu-day-llama3b-r16.tgz` (and `run.log`). On the laptop:
   `tar xzf gpu-day-llama3b-r16.tgz` inside `04-fine-tuning/`.
   Optional (Ollama bonus, ~6.4 GB): also download the files of `ft/merged/llama3b-r16/`
   into `04-fine-tuning/merged/llama3b-r16/`, then see "Fine-tuned model in local Ollama"
   in the README.
4. Stop the interactive session if it is still running (Session → Stop) so GPU quota is not
   spent idle. Kaggle gives ~30 GPU hours per week, which is enough for this.
