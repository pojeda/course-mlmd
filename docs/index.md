## Course Overview

Welcome to the Machine Learning and Deep Learning for Biomolecular Systems and Materials Science course. This 
course introduces machine learning (ML) for chemical engineering, with applications in molecular design,
property prediction, molecular structure prediction, and materials discovery.

## Prerequisites

You will need basic Python skills and, for the HPC2N exercises, access to a compute project. You can run
a Python script with ``python script.py`` in a terminal on an allocated compute node. Reserve login nodes
for tasks such as editing files and submitting jobs.

Jupyter notebooks let you edit code, run it and inspect results in the same window. To use Jupyter
on Kebnekaise, log in to the [HPC2N Portal](https://portal.hpc2n.umu.se/){:target="_blank"}
using your HPC2N credentials. Under Interactive Apps, choose
[Jupyter Notebook](https://docs.hpc2n.umu.se/tutorials/connections/#interactive__apps__-__jupyter__notebook){:target="_blank"} 
and select your project and run time. You can select ``any GPU``.

Once the job starts, connect to Jupyter to open a terminal or create a notebook.

### Set up Python for the course

Install the packages **once**. If you already have the `mlcourse` environment, skip to **Using the environment in later sessions**.

#### 1. Prepare the terminal

In JupyterLab, open **File → New → Terminal**. Use `cd` to go to your own course directory on project storage. Run the Bash commands in steps 1–4 in the same terminal, one block at a time. Lines starting with `#` are comments. If a command fails, stop and check its message before continuing.

```bash
# Check your working directory
pwd

# Load the course software
ml GCCcore/13.2.0 Python/3.11.5 JupyterLab/4.2.0 CUDA/12.6.0
python --version

# Keep Python packages from other environments out of the course environment
unset PYTHONPATH PYTHONHOME EBPYTHONPREFIXES PYTHONUSERBASE
unset PIP_TARGET PIP_PREFIX
export PYTHONNOUSERSITE=1

# Install packages in the active environment and skip the download cache
export PIP_USER=0
export PIP_NO_CACHE_DIR=1

# Give pip space to unpack the large CUDA packages
export TMPDIR="$PWD/.mlcourse-tmp"
mkdir -p -m 700 "$TMPDIR"
```

Check that Python reports `3.11.5`. The command `unset` removes a setting from this terminal. The command `export` passes a setting to programs you start here.

- `PYTHONNOUSERSITE=1` keeps packages from your personal Python package directory out of the course environment.
- `PIP_USER=0` and `PIP_NO_CACHE_DIR=1` apply the pip options `--no-user` and `--no-cache-dir` to every installation in this terminal.
- `TMPDIR` tells pip where to unpack files. `$PWD` is the directory printed by `pwd`. Using project storage helps avoid running out of space in `/scratch`.

#### 2. Create and activate the virtual environment

A virtual environment keeps the course packages in their own directory. The first command creates it. The second selects it for this terminal.

```bash
python -m venv mlcourse
source mlcourse/bin/activate
command -v python
python -m pip --version
```

Before installing anything, check that the Python path ends in `mlcourse/bin/python` and that the pip path contains `mlcourse/lib/python3.11`.

#### 3. Install the course packages

`python -m pip` runs the package installer belonging to the Python you just selected. The symbol `==` requests a specific version. Copy the commands in order.

```bash
# Installation tools and Jupyter support
python -m pip install --upgrade pip wheel
python -m pip install ipykernel
python -m pip install attrs idna threadpoolctl lxml requests

# General scientific computing
python -m pip install numpy==2.4.6 scipy pandas==2.3.3 matplotlib
python -m pip install scikit-learn==1.9.1 scikit-optimize joblib

# Chemical and molecular representations
python -m pip install rdkit==2026.9.3 selfies ase networkx biopython

# Chemical databases
python -m pip install pubchempy chembl_webresource_client

# Materials science
python -m pip install pymatgen matminer

# Deep learning
python -m pip install filelock 'typing-extensions>=4.10' 'sympy>=1.13.3' jinja2 fsspec
python -m pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126

# Visualization and interpretability
python -m pip install tensorboard shap==0.49.1

# Check package dependencies
python -m pip check
```

Look for `No broken requirements found.` The `+cu126` packages provide PyTorch and Torchvision for CUDA 12.6. The optional Day 3 QM9 exercise requires a separate DeepChem installation.

#### 4. Register the Jupyter kernel

A kernel is the program that runs the Python code in your notebook. Run this command **once** in the terminal. Copy all three lines together. Each backslash continues the command on the next line.

```bash
python -m ipykernel install --user --name mlcourse-cu126 --display-name "ML course (CUDA 12.6)" --env PYTHONPATH "" --env PYTHONHOME "" --env EBPYTHONPREFIXES "" --env PYTHONNOUSERSITE 1
```

Here `--user` registers the kernel for your account. The packages stay in `mlcourse`. The `--env` options keep the notebook's Python settings consistent with the terminal.

#### 5. Test the installation in a notebook

Open a notebook and choose **Kernel → Change Kernel → ML course (CUDA 12.6)**. Run the following Python code in a **notebook cell** using **Shift+Enter**.

```python
import sys
import numpy as np
import pandas as pd
import sklearn
import rdkit
import shap
import torch
import torchvision

print("Python executable:", sys.executable)
print("Python version:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("RDKit:", rdkit.__version__)
print("SHAP:", shap.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA version:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.ones((1000, 1000), device="cuda")
    y = x @ x
    print("Calculation device:", y.device)
    print("Result shape:", y.shape)
    print("First entry:", y[0, 0].item())
else:
    print("GPU test skipped. Check your GPU allocation and selected kernel.")
```

The Python path should end in `mlcourse/bin/python`. On an L40S, the last lines should look like this.

```text
CUDA version: 12.6
GPU available: True
GPU: NVIDIA L40S
Calculation device: cuda:0
Result shape: torch.Size([1000, 1000])
First entry: 1000.0
```

The `@` operator multiplies the matrices. Each entry is a dot product of two vectors of 1,000 ones, so its value is 1,000. If you see `GPU available: False` in a CPU session, you can still do the CPU exercises. Start a GPU session for this test.

#### Using the environment in later sessions

**In JupyterLab**, select **ML course (CUDA 12.6)**. You can start working immediately.

**In a new terminal**, return to the directory containing `mlcourse` and run the following commands.

```bash
ml GCCcore/13.2.0 Python/3.11.5 JupyterLab/4.2.0 CUDA/12.6.0
unset PYTHONPATH PYTHONHOME EBPYTHONPREFIXES PYTHONUSERBASE
export PYTHONNOUSERSITE=1
source mlcourse/bin/activate
```

When you finish, type `deactivate` in the terminal. This leaves your installed packages in place for the next session.

## Course Schedule

| Date/Time                       | Topic                         |
|---------------------------------|-------------------------------|
| Monday, 18 Jan., 14:00–16:00     | Module 1 (I), first part      |
| Tuesday, 19 Jan., 13:00–15:00    | Module 1 (I), second part     |
| Monday, 25 Jan., 14:00–16:00     | Module 1 (II), first part     |
| Tuesday, 26 Jan., 13:00–15:00    | Module 1 (II), second part    |
| Monday, 1 Feb., 14:00–16:00      | Module 1 (III), first part    |
| Tuesday, 2 Feb., 13:00–15:00     | Module 1 (III), second part   |
| Thursday, 4 Feb., 13:00–15:00    | Module 2 (I), first part      |
| Friday, 5 Feb., 13:00–15:00      | Module 2 (I), second part     |
| Monday, 15 Feb., 14:00–16:00     | Module 2 (II), first part     |
| Tuesday, 16 Feb., 13:00–15:00    | Module 2 (II), second part    |
| Thursday, 18 Feb., 13:00–15:00   | Module 2 (III)                |
