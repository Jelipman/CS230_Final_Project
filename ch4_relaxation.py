import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from nn_model import forward_propagation, huber, initialize_parameters, load_network, save_network

HERE = Path(__file__).resolve().parent
LAM = 0.1
C = 0.1
N_SPECIES = 36
LAYERS = [1 + N_SPECIES, 512, 512, 512, 512, 2 * N_SPECIES]
S0 = -4.0


def box_cox(Y):
    return (np.maximum(Y, 0.0) ** LAM - 1.0) / LAM


def signed_log(dB):
    return np.sign(dB) * np.log1p(np.abs(dB) / C)


def load_data(labels="Y1_nominal"):
    d = np.load(HERE / "data" / "ch4_states.npz")
    k = [i for i, s in enumerate(d["species"]) if s != "N2"]
    X = np.hstack([d["T"][:, None], box_cox(d["Y"][:, k])])
    Z = signed_log(box_cox(d[labels][:, k]) - box_cox(d["Y"][:, k]))
    J_dB = d["jac"].astype(np.float64)
    J_z = J_dB / (C + np.abs(d["jac_dB"]))[:, :, None]
    return X, Z, X[: len(J_dB)], J_dB, J_z


def split(n, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    return perm[n // 10:], perm[: n // 10]


def standardization(X_train, Z_train):
    return {"x_mu": X_train.mean(axis=0), "x_sd": X_train.std(axis=0) + 1e-12,
            "y_mu": Z_train.mean(axis=0), "y_sd": Z_train.std(axis=0) + 1e-12}


def relaxation_output(X, parameters, norm):
    out = tf.transpose(forward_propagation(tf.transpose(X), parameters, "gelu"))
    B = (X * norm["x_sd"] + norm["x_mu"])[:, 1:]
    q = norm["x_mu"][1:] + norm["x_sd"][1:] * out[:, :N_SPECIES]
    s = tf.clip_by_value(out[:, N_SPECIES:], -20.0, 5.0)
    one_minus_alpha = -tf.math.expm1(-tf.exp(s))
    return one_minus_alpha * (q - B)


def network_target(X, parameters, norm):
    dB = relaxation_output(X, parameters, norm)
    z = tf.sign(dB) * tf.math.log1p(tf.abs(dB) / C)
    return (z - norm["y_mu"]) / norm["y_sd"]


def network_jacobian(X, parameters, norm):
    with tf.GradientTape() as tape:
        tape.watch(X)
        Z = network_target(X, parameters, norm)
    return tape.batch_jacobian(Z, X)


def scale_jacobians(J, norm):
    return (J * norm["x_sd"][None, None, :] / norm["y_sd"][None, :, None]).astype(np.float32)


def row_scales(J_std):
    rows = np.median(np.linalg.norm(J_std, axis=2), axis=0)
    return np.maximum(rows, 1e-3 * np.median(rows)).astype(np.float32)


def model(X_train, Z_train, X_dev, Z_dev, XJ_train, J_train, XJ_dev, J_dev, w_jac=0.5, huber_delta=1.0,
          learning_rate=1e-3, final_learning_rate=1e-5, num_epochs=300, minibatch_size=1024, jac_batch=128,
          seed=1):
    norm_np = standardization(X_train, Z_train)
    norm = {k: tf.constant(v.astype(np.float32)) for k, v in norm_np.items()}
    sx = lambda X: ((X - norm_np["x_mu"]) / norm_np["x_sd"]).astype(np.float32)
    sz = lambda Z: ((Z - norm_np["y_mu"]) / norm_np["y_sd"]).astype(np.float32)
    Jtr, Jdv = scale_jacobians(J_train, norm_np), scale_jacobians(J_dev, norm_np)
    rows = row_scales(Jtr)
    Xtr, Ztr, Xdv, Zdv = sx(X_train), sz(Z_train), sx(X_dev), sz(Z_dev)
    XJtr, XJdv = sx(XJ_train), sx(XJ_dev)
    Jtr, Jdv = Jtr / rows[None, :, None], Jdv / rows[None, :, None]
    rows_t = tf.constant(rows[None, :, None])
    m, n_x = Xtr.shape

    parameters = initialize_parameters(LAYERS, seed)
    L = len(LAYERS) - 1
    parameters[f"b{L}"].assign(np.concatenate([np.zeros(N_SPECIES), np.full(N_SPECIES, S0)])[:, None]
                               .astype(np.float32))
    variables = list(parameters.values())
    steps = num_epochs * int(np.ceil(m / minibatch_size))
    schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        learning_rate, decay_steps=steps, decay_rate=final_learning_rate / learning_rate)
    optimizer = tf.keras.optimizers.Adam(schedule)
    minibatches = tf.data.Dataset.from_tensor_slices((Xtr, Ztr)) \
        .shuffle(m, seed=seed, reshuffle_each_iteration=True).batch(minibatch_size).prefetch(8)
    jac_batches = iter(tf.data.Dataset.from_tensor_slices((XJtr, Jtr))
                       .shuffle(len(XJtr), seed=seed, reshuffle_each_iteration=True).repeat().batch(jac_batch))

    def losses(X, Z, XJ, J):
        value_loss = tf.reduce_sum(tf.square(network_target(X, parameters, norm) - Z))
        jac_loss = tf.reduce_sum(huber(network_jacobian(XJ, parameters, norm) / rows_t - J, huber_delta)) / n_x
        return value_loss, jac_loss

    @tf.function
    def train_step(X, Z, XJ, J):
        with tf.GradientTape() as tape:
            value_loss, jac_loss = losses(X, Z, XJ, J)
            ratio = tf.cast(tf.shape(X)[0], tf.float32) / tf.cast(tf.shape(XJ)[0], tf.float32)
            loss = value_loss + w_jac * ratio * jac_loss
        grads = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(grads, variables))
        return value_loss, jac_loss

    dev = [tf.constant(a) for a in (Xdv, Zdv, XJdv, Jdv)]
    dev_losses = tf.function(lambda: losses(*dev))
    best, best_params = np.inf, [v.numpy() for v in variables]
    for epoch in range(num_epochs):
        for X, Z in minibatches:
            XJ, J = next(jac_batches)
            train_step(X, Z, XJ, J)
        value_dev, jac_dev = (float(v) for v in dev_losses())
        value_dev, jac_dev = value_dev / len(Xdv), jac_dev / len(XJdv)
        dev_cost = value_dev + w_jac * jac_dev
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"  epoch {epoch}: dev value loss {value_dev:.4f}, dev Jacobian loss {jac_dev:.4f}")
        if dev_cost < best:
            best, best_params = dev_cost, [v.numpy() for v in variables]
    for v, b in zip(variables, best_params):
        v.assign(b)
    return parameters, {**norm_np, "jac_rows": rows}


def evaluate(parameters, constants, X, Z, XJ, J_dB):
    norm = {k: tf.constant(constants[k].astype(np.float32)) for k in ("x_mu", "x_sd", "y_mu", "y_sd")}
    standardize = lambda A: tf.constant(((A - constants["x_mu"]) / constants["x_sd"]).astype(np.float32))
    z_true = (Z - constants["y_mu"]) / constants["y_sd"]
    z_net = network_target(standardize(X), parameters, norm).numpy()
    r2 = 1 - np.sum((z_net - z_true) ** 2) / np.sum((z_true - z_true.mean(axis=0)) ** 2)
    Xs = standardize(XJ)
    with tf.GradientTape() as tape:
        tape.watch(Xs)
        dB = relaxation_output(Xs, parameters, norm)
    J_net = tape.batch_jacobian(dB, Xs).numpy() / constants["x_sd"][None, None, :]
    rows = np.maximum(np.median(np.linalg.norm(J_dB, axis=2), axis=0), 1e-12)
    a, b = J_dB / rows[None, :, None], J_net / rows[None, :, None]
    corr = np.median([np.corrcoef(a[i].ravel(), b[i].ravel())[0, 1] for i in range(len(a))])
    rel = np.median(np.linalg.norm(b - a, axis=(1, 2)) / np.linalg.norm(a, axis=(1, 2)))
    print(f"  R^2 of the one-step targets {r2:.3f} ({len(X)} states); input gradients against the exact "
          f"Jacobian: correlation {corr:.3f}, relative error {100 * rel:.0f}% ({len(XJ)} states)")


def main():
    parser = argparse.ArgumentParser(description="Methane relaxation network with value and Jacobian loss")
    parser.add_argument("--evaluate", action="store_true", help="evaluate the report's network on the subset")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--w_jac", type=float, default=0.5, help="weight of the Jacobian loss (0 = values only)")
    args = parser.parse_args()
    X, Z, XJ, J_dB, J_z = load_data()
    if args.evaluate:
        parameters, constants = load_network(HERE / "weights" / "ch4_nominal.npz")
        print("report's network on the subset (states from its training data):")
        evaluate(parameters, constants, X, Z, XJ, J_dB)
        return
    tr, dv = split(len(X))
    jtr, jdv = split(len(XJ))
    parameters, constants = model(X[tr], Z[tr], X[dv], Z[dv], XJ[jtr], J_z[jtr], XJ[jdv], J_z[jdv],
                                  w_jac=args.w_jac, num_epochs=args.epochs)
    (HERE / "outputs").mkdir(exist_ok=True)
    save_network(HERE / "outputs" / "ch4_network.npz", parameters, **constants)
    print("trained network on the held-out dev states:")
    evaluate(parameters, constants, X[dv], Z[dv], XJ[jdv], J_dB[jdv])


if __name__ == "__main__":
    main()
