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
and select your project and run time. A CPU node (``any``) is sufficient for Day 1. Select ``any GPU`` for the optional timing comparison.

Once the job starts, connect to Jupyter to open a terminal or create a notebook.

### Example for Day 1

In a Jupyter terminal, check that the example modules below are available for your session. Use the same Python environment when you relaunch Jupyter.

```bash
ml GCCcore/13.2.0 JupyterLab/4.2.0  CUDA/12.6.0                                                                                               
                                                                                                                                              
python -m venv day1                                                                                                                           
source day1/bin/activate                                                                                                                      
                                                                                                                                              
python -m pip install --no-cache-dir ipykernel                                                                                     
python -m pip install --no-cache-dir scikit-learn numpy                                                                                                 
python -m pip install --no-cache-dir matplotlib                                                                                                         
python -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126                                    
python -m ipykernel install --user --name=day1
```

Then, create a new Jupyter notebook selecting the kernel ``day1`` that you recently created. Test that 
the kernel is working by executing 

```python
import numpy, sklearn, matplotlib, torch
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
```

in your notebook. 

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
