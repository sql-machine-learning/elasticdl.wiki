# TensorFlow Transform in ElasticDL Explore

## Why TF-Transform in ElasticDL

Data preprocess is an important part before model training in the entire ML pipeline.
Consistency between offline and online.

Analyzer
Inter Column Calculation

## Challenges

## Integration with SQLFlow

## Open Questions
1. From [official tutorial example](https://github.com/tensorflow/transform/blob/master/examples/census_example.py), TF-Transform is integrated with Estimator. While exporting the model as SavedModel, we need construct the serving_input_fn from the tf_transform_output to define the inference signature. For TF2.0, we are using keras the define the model and inference signature is generated automatically in this case. Model with feature columns works fine. Not sure whether it works well with TF-Transform + Feature Columns?