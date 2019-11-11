# TensorFlow Transform in ElasticDL Explore

## Why TF-Transform in ElasticDL

Data preprocess is an important part before model training in the entire ML pipeline.
Consistency between offline and online.

Analyzer
Inter Column Calculation

## Challenges

## Integration with SQLFlow

Please check the typical SQL expression for model training as follows. **SELECT * From iris.train** means retriving data from the data source. It's mapped to SQL query in database or Odps SQL in Odps table. **COLUMN sepal_length, sepal_width** is mapped to feature_column array.  
We need extend the synatx to fully express the TF-Transform logic. The key of the transform process is an user defined preprocess_fn. We can use transform Api and TF ops to define the process logic, and it's a TF graph and can be serialized to SavedModel. The preprocess_fn is flexible, we recommend to define it in a separate python fine and refer it in the SQL expression.

```SQL
SELECT *
FROM iris.train
TO TRAIN DNNClassifier
WITH model.n_classes = 3, model.hidden_units = [10, 20]
COLUMN sepal_length, sepal_width, petal_length, petal_width
LABEL class
INTO sqlflow_models.my_dnn_model;
```

## Open Questions
1. From [official tutorial example](https://github.com/tensorflow/transform/blob/master/examples/census_example.py), TF-Transform is integrated with Estimator. While exporting the model as SavedModel, we need construct the serving_input_fn from the tf_transform_output to define the inference signature. For TF2.0, we are using keras the define the model and inference signature is generated automatically in this case. Model with feature columns works fine. Not sure whether it works well with TF-Transform + Feature Columns?