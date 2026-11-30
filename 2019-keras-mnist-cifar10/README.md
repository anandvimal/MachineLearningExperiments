# 2019 Keras experiments: MNIST and CIFAR-10

Iterations of deep learning experiments on public datasets (Feb 2019, Google Colab, Keras 2.x),
following chapter 1 of *Deep Learning with Keras*. Each notebook changes one thing and records the result.

| Notebook | Change | Test accuracy |
|---|---|---|
| `mnist/mnist_keras_1_0` | 1 dense layer + softmax, SGD, 200 epochs | 92.27% |
| `mnist/mnist_keras_1_1` | 2 hidden layers (128, ReLU), 20 epochs | 94.61% |
| `mnist/mnist_keras_1_2` | + dropout 0.3, 250 epochs | 97.78% |
| `mnist/mnist_keras_1_3` | RMSprop, 20 epochs | 97.87% |
| `cifar10/cifar_10v1_0` | 1 conv + maxpool + dense, RMSprop | 66.11% |
| `cifar10/cifar_10v1_1` | deeper CNN (conv-conv-pool-dropout ×2) | 78.26% |
| `cifar10/cifar_10v1_2` | planned image augmentation (unfinished: code is a copy of 1.1) | 78.26% |

These use the 2019 Keras API (`keras.layers.core`, `np_utils`) and don't run on current TensorFlow as-is.
