import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from ch4_relaxation import load_data, network_target, split
from nn_model import huber, load_network, save_network

HERE = Path(__file__).resolve().parent


def target_change(constants):
    X, Z_nominal, _, _, _ = load_data("Y1_nominal")
    _, Z_sample, _, _, _ = load_data("Y1_sample")
    return X, (Z_sample - Z_nominal) / constants["y_sd"]


def model(parameters, constants, X_train, D_train, X_dev, D_dev, learning_rate=5e-5, final_learning_rate=1e-6,
          num_epochs=40, minibatch_size=1024, huber_delta=3.0, floor=0.01, seed=1):
    norm = {k: tf.constant(constants[k].astype(np.float32)) for k in ("x_mu", "x_sd", "y_mu", "y_sd")}
    sx = lambda X: ((X - constants["x_mu"]) / constants["x_sd"]).astype(np.float32)
    scale = np.sqrt(np.mean(D_train ** 2, axis=0))
    scale = np.maximum(scale, floor * np.median(scale)).astype(np.float32)
    Xtr, Dtr = sx(X_train), (D_train / scale).astype(np.float32)
    Xdv, Ddv = tf.constant(sx(X_dev)), tf.constant((D_dev / scale).astype(np.float32))
    scale_t = tf.constant(scale)
    nominal = {k: tf.constant(v.numpy()) for k, v in parameters.items()}
    m = Xtr.shape[0]

    variables = list(parameters.values())
    steps = num_epochs * int(np.ceil(m / minibatch_size))
    schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        learning_rate, decay_steps=steps, decay_rate=final_learning_rate / learning_rate)
    optimizer = tf.keras.optimizers.Adam(schedule)
    minibatches = tf.data.Dataset.from_tensor_slices((Xtr, Dtr)) \
        .shuffle(m, seed=seed, reshuffle_each_iteration=True).batch(minibatch_size).prefetch(8)

    def change_error(X, D):
        return (network_target(X, parameters, norm) - network_target(X, nominal, norm)) / scale_t - D

    @tf.function
    def train_step(X, D):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(huber(change_error(X, D), huber_delta))
        grads = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(grads, variables))
        return loss

    dev_error = tf.function(lambda: change_error(Xdv, Ddv))
    best, best_params = np.inf, [v.numpy() for v in variables]
    for epoch in range(num_epochs):
        for X, D in minibatches:
            train_step(X, D)
        u = dev_error()
        dev_cost = float(tf.reduce_sum(huber(u, huber_delta))) / len(Xdv)
        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print(f"  epoch {epoch}: dev loss {dev_cost:.4f}, unexplained share of the change "
                  f"{float(tf.reduce_mean(tf.square(u))):.3f}")
        if dev_cost < best:
            best, best_params = dev_cost, [v.numpy() for v in variables]
    for v, b in zip(variables, best_params):
        v.assign(b)
    return parameters


def evaluate(fine_tuned, nominal, constants, X, D):
    norm = {k: tf.constant(constants[k].astype(np.float32)) for k in ("x_mu", "x_sd", "y_mu", "y_sd")}
    Xs = tf.constant(((X - constants["x_mu"]) / constants["x_sd"]).astype(np.float32))
    change = (network_target(Xs, fine_tuned, norm) - network_target(Xs, nominal, norm)).numpy()
    share = np.mean((change - D) ** 2, axis=0) / np.mean(D ** 2, axis=0)
    r = np.corrcoef(change.ravel(), D.ravel())[0, 1]
    print(f"  unexplained share of the change: median {np.median(share):.2f} over the 36 species "
          f"(worst {share.max():.2f}); correlation of network and label changes {r:.3f} ({len(X)} states)")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the methane network to a sampled reaction model")
    parser.add_argument("--evaluate", action="store_true", help="evaluate the report's fine-tuned network")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    nominal, constants = load_network(HERE / "weights" / "ch4_nominal.npz")
    X, D = target_change(constants)
    if args.evaluate:
        fine_tuned, _ = load_network(HERE / "weights" / "ch4_sample04_finetuned.npz")
        print("report's fine-tuned network for sample 4 on the subset (states from its training data):")
        evaluate(fine_tuned, nominal, constants, X, D)
        return
    tr, dv = split(len(X))
    parameters, _ = load_network(HERE / "weights" / "ch4_nominal.npz")
    parameters = model(parameters, constants, X[tr], D[tr], X[dv], D[dv], num_epochs=args.epochs)
    (HERE / "outputs").mkdir(exist_ok=True)
    save_network(HERE / "outputs" / "ch4_sample04_finetuned.npz", parameters, **constants)
    print("fine-tuned network on the held-out dev states:")
    evaluate(parameters, nominal, constants, X[dv], D[dv])


if __name__ == "__main__":
    main()
