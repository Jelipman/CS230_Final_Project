import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from nn_model import forward_propagation, initialize_parameters, load_network, save_network

HERE = Path(__file__).resolve().parent
DATA = np.load(HERE / "data" / "h2_ignition.npz")
LAYERS = [10, 128, 128, 128, 1]
LOG_FACTOR = np.log10(1.25)


def training_set(perturbed_share, n_samples=60000, seed=0):
    rng = np.random.default_rng(seed)
    n_pert = int(round(perturbed_share * n_samples))
    i_traj = rng.permutation(len(DATA["y_traj"]))[: n_samples - n_pert]
    i_pert = rng.permutation(len(DATA["y_pert"]))[:n_pert]
    X = np.vstack([DATA["X_traj"][i_traj], DATA["X_pert"][i_pert]])
    Y = np.concatenate([DATA["y_traj"][i_traj], DATA["y_pert"][i_pert]])
    perm = rng.permutation(len(Y))
    n_dev = len(Y) // 10
    return X[perm[n_dev:]], Y[perm[n_dev:]], X[perm[:n_dev]], Y[perm[:n_dev]]


def model(X_train, Y_train, X_dev, Y_dev, learning_rate=1e-3, num_epochs=400, minibatch_size=512,
          patience=20, seed=1):
    x_mu, x_sd = X_train.mean(axis=0), X_train.std(axis=0) + 1e-12
    y_mu, y_sd = Y_train.mean(), Y_train.std() + 1e-12
    Xtr = ((X_train - x_mu) / x_sd).astype(np.float32)
    Ytr = ((Y_train - y_mu) / y_sd).astype(np.float32)[:, None]
    Xdv = ((X_dev - x_mu) / x_sd).astype(np.float32)
    Ydv = ((Y_dev - y_mu) / y_sd).astype(np.float32)[:, None]
    m = Xtr.shape[0]

    parameters = initialize_parameters(LAYERS, seed)
    variables = list(parameters.values())
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    minibatches = tf.data.Dataset.from_tensor_slices((Xtr, Ytr)) \
        .shuffle(m, seed=seed, reshuffle_each_iteration=True).batch(minibatch_size).prefetch(8)

    @tf.function
    def train_step(X, Y):
        with tf.GradientTape() as tape:
            Z = forward_propagation(tf.transpose(X), parameters)
            loss = tf.reduce_sum(tf.square(Z - tf.transpose(Y)))
        grads = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(grads, variables))
        return loss

    best, best_params, wait = np.inf, [v.numpy() for v in variables], 0
    for epoch in range(num_epochs):
        train_cost = sum(float(train_step(X, Y)) for X, Y in minibatches) / m
        Zdv = forward_propagation(tf.transpose(Xdv), parameters)
        dev_cost = float(tf.reduce_sum(tf.square(Zdv - tf.transpose(Ydv)))) / len(Xdv)
        if epoch % 10 == 0:
            print(f"  epoch {epoch}: train cost {train_cost:.5f}, dev cost {dev_cost:.5f}")
        if dev_cost < best - 1e-6:
            best, best_params, wait = dev_cost, [v.numpy() for v in variables], 0
        else:
            wait += 1
            if wait >= patience:
                break
    for v, b in zip(variables, best_params):
        v.assign(b)
    return parameters, {"x_mu": x_mu, "x_sd": x_sd, "y_mu": np.atleast_1d(y_mu), "y_sd": np.atleast_1d(y_sd)}


def predict(parameters, constants, X):
    Xs = ((np.atleast_2d(X) - constants["x_mu"]) / constants["x_sd"]).astype(np.float32)
    Z = forward_propagation(tf.transpose(Xs), parameters).numpy().ravel()
    return Z * constants["y_sd"][0] + constants["y_mu"][0]


def median_error(parameters, constants, X, y):
    return 100 * (10 ** np.median(np.abs(predict(parameters, constants, X) - y)) - 1)


def sensitivity(parameters, constants, X0, Xp):
    base = predict(parameters, constants, X0)
    pert = predict(parameters, constants, Xp.reshape(-1, Xp.shape[-1])).reshape(Xp.shape[:-1])
    return (pert - base[:, None]) / LOG_FACTOR


def peroxide_share(S):
    a = np.abs(S)
    return (a[..., 3] + a[..., 4]) / a.sum(axis=-1)


def evaluate(name, parameters, constants):
    err_traj = median_error(parameters, constants, DATA["X_test_traj"], DATA["y_test_traj"])
    err_pert = median_error(parameters, constants, DATA["X_test_pert"], DATA["y_test_pert"])
    r = [np.corrcoef(sensitivity(parameters, constants, DATA[f"map{c}_X0"], DATA[f"map{c}_Xp"]).T.ravel(),
                     DATA[f"map{c}_S"].ravel())[0, 1] for c in (0, 1)]
    S_grid = sensitivity(parameters, constants, DATA["grid_X0"], DATA["grid_Xp"])
    agree = 100 * np.mean((peroxide_share(S_grid) > 0.5) == (peroxide_share(DATA["grid_S"]) > 0.5))
    print(f"network {name}: test error {err_traj:.1f}% on trajectory states and {err_pert:.1f}% on perturbed "
          f"states, attribution agreement r = {np.mean(r):.2f}, explosion-limit agreement {agree:.0f}%")


def main():
    parser = argparse.ArgumentParser(description="Hydrogen ignition delay, networks A and C")
    parser.add_argument("--evaluate", action="store_true", help="evaluate the report's networks in weights/")
    parser.add_argument("--epochs", type=int, default=400, help="maximum number of epochs")
    args = parser.parse_args()
    for name, share in (("A", 0.0), ("C", 0.19)):
        if args.evaluate:
            parameters, constants = load_network(HERE / "weights" / f"h2_network_{name}.npz")
        else:
            (HERE / "outputs").mkdir(exist_ok=True)
            print(f"training network {name} ({100 * share:.0f}% perturbed states)")
            X_train, Y_train, X_dev, Y_dev = training_set(share)
            parameters, constants = model(X_train, Y_train, X_dev, Y_dev, num_epochs=args.epochs)
            save_network(HERE / "outputs" / f"h2_network_{name}.npz", parameters, **constants)
        evaluate(name, parameters, constants)


if __name__ == "__main__":
    main()
