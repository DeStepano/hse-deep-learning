#!/usr/bin/env python3
"""Build the self-contained Jupyter notebook from the jupytext sources.

The notebook is what gets executed on Kaggle. The sources are kept as normal
Python modules so they can be linted and reused.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def split_cells(text):
    """Split a jupytext percent file into cells.

    Returns a list of dicts: {"type": "markdown"|"code"|"insert", "lines": [...]}.
    """
    lines = text.splitlines()
    cells = []
    current = None
    for line in lines:
        m = re.match(r"^# %%(.*)$", line)
        if m:
            if current is not None:
                cells.append(current)
            marker = m.group(1).strip()
            if marker == "[markdown]":
                current = {"type": "markdown", "lines": []}
            elif marker.startswith("[insert "):
                current = {"type": "insert",
                           "file": marker[len("[insert "):-1].strip(),
                           "lines": []}
            else:
                current = {"type": "code", "lines": []}
        else:
            if current is None:
                current = {"type": "code", "lines": []}
            current["lines"].append(line)
    if current is not None:
        cells.append(current)
    return cells


def markdown_lines(lines):
    out = []
    for line in lines:
        if line.startswith("# "):
            out.append(line[2:])
        elif line == "#":
            out.append("")
        else:
            out.append(line)
    return "\n".join(out).strip() + "\n"


def code_lines(lines):
    while lines and lines[0].strip() == "":
        lines = lines[1:]
    while lines and lines[-1].strip() == "":
        lines = lines[:-1]
    return "\n".join(lines) + "\n"


def make_cell(kind, source, idx):
    cell = {"cell_type": kind, "id": f"cell_{idx:04d}", "metadata": {}}
    if kind == "markdown":
        cell["source"] = source
    else:
        cell["source"] = source
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook():
    cells = []
    idx = 0

    def add(kind, source):
        nonlocal idx
        idx += 1
        cells.append(make_cell(kind, source, idx))

    intro = split_cells((SRC / "notebook_intro.py").read_text())
    for cell in intro:
        if cell["type"] == "markdown":
            add("markdown", markdown_lines(cell["lines"]))
        elif cell["type"] == "code":
            add("code", code_lines(cell["lines"]))
        elif cell["type"] == "insert":
            module = (SRC / cell["file"]).read_text()
            if cell["file"] == "train_utils.py":
                # In the notebook build_model/count_parameters are already
                # defined by the previous cell; drop the module import.
                module = module.replace(
                    "from edgemtsc_models import build_model, count_parameters\n",
                    "")
            add("code", module.strip() + "\n")

    for fname in ("experiment_run.py", "experiment_figures.py",
                  "experiment_report.py"):
        for cell in split_cells((SRC / fname).read_text()):
            if cell["type"] == "markdown":
                add("markdown", markdown_lines(cell["lines"]))
            elif cell["type"] == "code":
                add("code", code_lines(cell["lines"]))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "hw1_edge_mtsc.ipynb"
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({out.stat().st_size/1024:.1f} KB, {len(cells)} cells)")


def build_smoke_notebook():
    """A small kernel to verify EdgeMTSC on the Kaggle torch version."""
    model_code = (SRC / "edgemtsc_models.py").read_text()
    test_code = '''
import copy, time, torch, numpy as np
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU is required"
print("gpu", torch.cuda.get_device_name(0))

names = ["MLP", "CNN1D", "EdgeMTSC-K5", "EdgeMTSC-K13",
         "EdgeMTSC-K47", "EdgeMTSC-noIMP", "EdgeMTSC-noMS"]
for C, L, K in [(9, 144, 25), (8, 256, 3)]:
    for name in names:
        model = build_model(name, C, L, K).cuda()
        x = torch.randn(4, C, L, device="cuda")
        y = torch.randint(0, K, (4,), device="cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        out = model(x)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        opt.step()
        assert out.shape == (4, K), (name, out.shape)
        if name.startswith("EdgeMTSC"):
            model.eval()
            with torch.no_grad():
                before = model(x)
            merged = copy.deepcopy(model)
            merged.merge(torch.device("cuda"))
            merged.eval()
            with torch.no_grad():
                after = merged(x)
            diff = float((before - after).abs().max())
            print(f"{name:16s} C={C} L={L} merge max|diff|={diff:.2e}")
            assert diff < 1e-3, (name, diff)
        else:
            print(f"{name:16s} C={C} L={L} ok")
        del model
        torch.cuda.empty_cache()
print("MODEL SMOKE OK")
with open("/kaggle/working/model_smoke_ok.txt", "w") as f:
    f.write("ok\\n")
'''
    cells = [
        make_cell("markdown", "# EdgeMTSC model smoke test\n", 1),
        make_cell("code", model_code.strip() + "\n", 2),
        make_cell("code", test_code.strip() + "\n", 3),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    kdir = ROOT / "kaggle" / "model_smoke"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "model_smoke.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1))
    meta = {
        "id": "your-kaggle-username/hw1-edge-mtsc-model-smoke",
        "title": "hw1 edge mtsc model smoke",
        "code_file": "model_smoke.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=1))
    print(f"wrote {kdir/'model_smoke.ipynb'}")


def build_runner():
    """Runner notebook: nbconvert --execute the real notebook and keep outputs."""
    code = '''
import os, sys, shutil, subprocess
from pathlib import Path

print("runner: python", sys.version)
import torch
print("runner: torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU is required"

work = Path("/kaggle/working")
work.mkdir(parents=True, exist_ok=True)

src_candidates = list(Path("/kaggle/input").rglob("hw1_edge_mtsc.ipynb"))
if not src_candidates:
    raise FileNotFoundError("hw1_edge_mtsc.ipynb not found in /kaggle/input")
src = src_candidates[0]
print("runner: source notebook", src, src.stat().st_size)
shutil.copy2(src, work / "hw1_edge_mtsc.ipynb")

cmd = [
    sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
    "--ExecutePreprocessor.timeout=-1",
    "--ExecutePreprocessor.kernel_name=python3",
    "--output", "hw1_edge_mtsc_executed.ipynb",
    "hw1_edge_mtsc.ipynb",
]
print("runner: starting", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd=str(work), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = []
with open(work / "nbconvert.log", "w") as log:
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        lines.append(line)
rc = proc.wait()
print("runner: nbconvert return code", rc)
if rc != 0:
    print("runner: FAILED; last 80 log lines:")
    print("".join(lines[-80:]))
    raise SystemExit(rc)
print("runner: OK")
'''
    cells = [
        make_cell("markdown", "# HW1 EdgeMTSC runner\n", 1),
        make_cell("code", code.strip() + "\n", 2),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    kdir = ROOT / "kaggle" / "runner"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "runner.ipynb").write_text(
        json.dumps(nb, ensure_ascii=False, indent=1))
    meta = {
        "id": "your-kaggle-username/hw1-edge-mtsc-run",
        "title": "hw1 edge mtsc run",
        "code_file": "runner.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["your-kaggle-username/hw1-edgemtsc-data"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=1))
    print(f"wrote {kdir/'runner.ipynb'}")


if __name__ == "__main__":
    build_notebook()
    build_smoke_notebook()
    build_runner()
