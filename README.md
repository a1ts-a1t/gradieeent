in-house neural net toy. going off of the good work done at [neural networks and deep learning](http://neuralnetworksanddeeplearning.com/).

## usage

check it out

```rust
let mut nw = NetworkBuilder::new()
    .with_input_size(784)
    .with_cost_fn(CostFn::CrossEntropy)
    .with_learning_rate(3.0)
    .add_layer_rand(30, ActivationFn::Sigmoid)
    // layers add in order, so this is the output layer
    .add_layer_rand(10, ActivationFn::Sigmoid)
    .build();

nw.train_batch(training_batch);
nw.evaluate_batch(test_batch);
```

## caveats

oh god where do i start?

* runs in sequence (blegh) and on the cpu (bleghhh)
* narrow range of supported architecture
* fragile serialization schema

don't use this for anything serious. it's a toy!

