# ElasticDL Serving Solution Explore

## Motivation

Besides training, model serving is a very important part in the end-to-end machine learning lifecycle. Publishing the trained model as a service in production can make the model valuable in the real world.

At the current stage, ElasticDL focuses on the **training** part. We don't have our own or can't any reuse existed serving infrastructure to serve our trained models. Our target is to figure out the serving solution.

## Direction

|                            | Master Storage | AllReduce |        Parameter Server       |
|----------------------------|:--------------:|:---------:| ------------------------------|
| Small or Medium Size Model |   SavedModel   | SavedModel|            SavedModel         |
| Large Size Model           |      N/A       |    N/A    | Distributed Parameter Serving |

Store the ElasticDL model in the **SavedModel** format.\
[SavedModel](https://www.tensorflow.org/guide/saved_model?hl=zh_cn) is the universal serialization format for tensorflow models. It's language neutral and can be loaded by multiple frameworks (such as TFServing, TFLite, TensorFlow.js and so on). We choose to store the ElaticDL model into SavedModel format. In this way, we can leverage various mature solutions to serving our model in different scenarios.

## Challenges

* **How to save the model trained with parameter server as SavedModel?**\
  For the model of large size, we are designing parameter server to restore the variables and embeddings. Currently we use Redis as a temporary solution. In our model definition, we use ElasticDL.Embedding instead of tf.keras.layers.Embedding to interact with our parameter server. ElasticDL.Embedding use tf.py_function to invoke Rpc to call the parameter server.\
  But in the stage of saving model, the customized ElasticDL.Embedding layer is not mapped to any native TensorFlow op and can't be saved into SavedModel. The embedding vectors stored in parameter server are lost. The embedding look up can't work in the serving process.

## Ideas and Experiments

## Open Question

* Is the following scenario possible? User writes tf.keras.layer.Embedding in the model definition. While running the model in ElasticDL, if PS is turned on, the keras native Embedding layer is replaced with ElasticDL.Embedding layer to interact with parameter server. In this way, user can write the model using TensorFlow native Api, but can execute in distributed way in ElasticDL. It's more user friendly.
