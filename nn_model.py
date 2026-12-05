import numpy as np
import tensorflow as tf


def initialize_parameters(layer_dims, seed=1):
    parameters = {}
    for l in range(1, len(layer_dims)):
        initializer = tf.keras.initializers.GlorotNormal(seed=100 * seed + l)
        parameters[f"W{l}"] = tf.Variable(initializer(shape=(layer_dims[l], layer_dims[l - 1])), name=f"W{l}")
        parameters[f"b{l}"] = tf.Variable(tf.zeros((layer_dims[l], 1)), name=f"b{l}")
    return parameters


ACTIVATIONS = {
    "relu": tf.nn.relu,
    "gelu": lambda Z: tf.nn.gelu(Z, approximate=False),
}


def forward_propagation(X, parameters, activation="relu"):
    act = ACTIVATIONS[activation]
    L = len(parameters) // 2
    A = X
    for l in range(1, L):
        A = act(tf.matmul(parameters[f"W{l}"], A) + parameters[f"b{l}"])
    return tf.matmul(parameters[f"W{L}"], A) + parameters[f"b{L}"]


def huber(u, delta):
    a = tf.abs(u)
    return tf.where(a <= delta, 0.5 * tf.square(u), delta * (a - 0.5 * delta))


def save_network(path, parameters, **constants):
    np.savez(path, **{k: v.numpy() for k, v in parameters.items()}, **constants)


def load_network(path):
    f = np.load(path)
    names = [k for k in f.files if k[0] in "Wb" and k[1:].isdigit()]
    parameters = {k: tf.Variable(f[k]) for k in sorted(names, key=lambda k: (int(k[1:]), k[0]))}
    constants = {k: f[k] for k in f.files if k not in names}
    return parameters, constants
