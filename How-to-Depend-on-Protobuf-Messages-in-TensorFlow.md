We are considering reusing the [TensorProto message](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/framework/tensor.proto) defined in TensorFlow.  This requires us to be able to build TensorFlow's .proto files into Python and Go source code.  This guide explains how to do this.

## Install Protobuf Tools

To convert .proto files into .go and .py files, we need protoc, the protobuf compilers, and its Go and Python plugins.

- To install protoc, we can use this shell script https://github.com/sql-machine-learning/sqlflow/blob/develop/scripts/docker/install-protobuf.bash.

- To install Go plugin, we can run the following command

  https://github.com/sql-machine-learning/sqlflow/blob/2f6ea522cbd54caff756f316735e4b68ca9ee374/scripts/docker/install-go.bash#L20

