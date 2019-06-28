A call to `elasticdl.predict` looks like the following:

```python
elasticdl.predict(
    data='/filestore/yiwang/imagenet/test/*.recordio',
    trained_model='/filestore/tony/my_keras_model',
    output='/filestore/yiwang/imagenet-eval.recordio')
```

It needs to

1. build and push a Docker image, and
1. launch a distributed ElasticDL job of the type "predict".

The Docker image must contain the model zoo used to train the model `trained_model='/filestore/tony/my_keras_model'`.

A key question is what information must be in the directory `/filestore/tony/my_keras_model`.

1. A Docker image commit ID.

   We need this ID to refer to the Docker image built during the call of `elasticdl.train`.  In this image, we have the model zoo used to train the model.  Then, `elasticdl.predict` could build the Docker image for the distributed prediction job from this commit ID.

1. Other parameters passed to `elasticdl.train`, including 
   - `model_class`
   - `input_function`
   - `loss`
   - `optimizer`

1. Model parameters as a map from parameter name to parameter value tensors, defined in [`elasticdl.proto`](https://github.com/wangkuiyi/elasticdl/blob/e06618af50cc9507e0b59473f4b97c066fa04870/elasticdl/proto/elasticdl.proto#L51-L54).

 
 
 

