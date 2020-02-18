# Feature Column or Keras Preprocessing Layer

## Problem

There are two options for feature engineering in TensorFlow: [feature column api](https://tensorflow.google.cn/api_docs/python/tf/feature_column) and keras preprocessing layers ([numeric inputs](https://github.com/keras-team/governance/blob/master/rfcs/20190502-preprocessing-layers.md) and [categorical inputs](https://github.com/tensorflow/community/pull/188)).

In the [data analysis and transform design](https://github.com/sql-machine-learning/elasticdl/blob/develop/docs/designs/data_transform.md), we proposed some [transform functions](https://github.com/sql-machine-learning/elasticdl/blob/develop/docs/designs/data_transform.md#sqlflow-syntax-extension) to extend the `COLUMN` syntax. We will generate the python code for feature engineering from the `COLUMN` clause. We will discuss which api the generated code is built upon - feature column or keras preprocess layer?

## Long Term Trend From Open Source Community

In the motivation part from the [RFC](https://github.com/tensorflow/community/pull/188/files) named `Keras Category Inputs`, we can see that the community plans to develop Keras Preprocess Layer to replace the feature column api. These layers will be released in TF2.2.

Three pain points for feature column are mentinod in this doc. The following points are copied from the RFC:

```MARKDOWN
* Users have to define both feature columns and Keras Inputs for the model, resulting in code duplication and deviation from DRY (Do not repeat yourself) principle. See this [Github issue](https://github.com/tensorflow/tensorflow/issues/27416).
* Users with large dimension categorical inputs will incur large memory footprint and computation cost, if wrapped with indicator column through `tf.keras.layers.DenseFeatures`.
* Currently there is no way to correctly feed Keras linear model or dense layer with multivalent categorical inputs or weighted categorical inputs.
```

*TODO: Add examples to explain these three points* 

## How to develop common models with feature column and keras preprocess layers

1. DNN
2. Wide And Deep
3. DeepFM

## What should we do to cover the transform functions in SQLFlow

### Feature Column

1. Add a new [concat_column](https://github.com/sql-machine-learning/elasticdl/pull/1719) for the [`CONCAT`](https://github.com/sql-machine-learning/elasticdl/issues/1723) transform function.

### Keras Preprocess Layer

1. The built-in preprocess layer will be released in TF2.2. For the version (< 2.2), we will implement the layers with the same definition. For the version (>= 2.2), we will use the built-in layer directly.  
2. The built-in layers won't cover the `CONCAT` function. We will provide the layer in ElasticDL pip package.  

## Integration with SQLFlow Model Zoo
