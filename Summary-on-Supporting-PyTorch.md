# Workflow description about ElasticDL

### About start command:
elasticdl train --image_name=elasticdl:mnist:
[tutorials/elasticdl_local.md](https://github.com/sql-machine-learning/elasticdl/blob/develop/docs/tutorials/elasticdl_local.md)

setup entry:
[elasticdl=elasticdl_client.main:main](https://github.com/sql-machine-learning/elasticdl/blob/7df61c6be9c649e52cabc68d71f02b1b81474214/setup_client.py#L34)

### Create master:
[elasticdl_client/api.py](https://github.com/sql-machine-learning/elasticdl/blob/7df61c6be9c649e52cabc68d71f02b1b81474214/elasticdl_client/api.py#L234)

### Run worker:
run task (training/evaluation/prediction).Only calculate the gradient and report gradient to ps.

[worker/mian.py](https://github.com/sql-machine-learning/elasticdl/blob/7df61c6be9c649e52cabc68d71f02b1b81474214/elasticdl/python/worker/main.py#L26)

[elastic/python/worker/worker.py](https://github.com/sql-machine-learning/elasticdl/blob/7df61c6be9c649e52cabc68d71f02b1b81474214/elasticdl/python/worker/worker.py#L665)

### PS Client:
Push parameters to PS:[elastic/python/worker/ps_client.py](https://github.com/sql-machine-learning/elasticdl/blob/7df61c6be9c649e52cabc68d71f02b1b81474214/elasticdl/python/worker/ps_client.py#L32)
***

### How to print gradient information directly in PyTorch.
Usually, we train in PyTorch with an `optimizer`.
