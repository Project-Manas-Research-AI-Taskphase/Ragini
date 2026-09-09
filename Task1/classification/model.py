from pathlib import Path

import numpy as np


data_path = Path(__file__).with_name("candy-data.csv")
data = np.genfromtxt(data_path, delimiter=",", skip_header=1)

rng = np.random.default_rng()
rng.shuffle(data)

y = (data[:, -1] > 50).astype(float)
x = data[:, 1:10]

x_folds = np.array_split(x, 5)
y_folds = np.array_split(y, 5)


def train_test(fold_index, x_folds, y_folds):
    x_test = x_folds[fold_index]
    y_test = y_folds[fold_index]
    x_train = np.concatenate(
        [fold for index, fold in enumerate(x_folds) if index != fold_index]
    )
    y_train = np.concatenate(
        [fold for index, fold in enumerate(y_folds) if index != fold_index]
    )
    return x_train, x_test, y_train, y_test


def initialize(feature_count):
    weights = rng.random(feature_count)
    bias = rng.random()
    return weights, bias


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def predict(x, weights, bias):
    return sigmoid(np.dot(x, weights) + bias)


def compute_cost(y, predictions):
    epsilon = 1e-15
    predictions = np.clip(predictions, epsilon, 1 - epsilon)
    return -np.mean(
        y * np.log(predictions) + (1 - y) * np.log(1 - predictions)
    )


def update_parameters(x, y, predictions, bias, weights, learning_rate):
    error = predictions - y
    bias_gradient = np.mean(error)
    weight_gradient = np.dot(error, x) / len(y)
    return (
        bias - learning_rate * bias_gradient,
        weights - learning_rate * weight_gradient,
    )


def run_gradient_descent(
    x, y, learning_rate, max_iterations, stopping_threshold=1e-6
):
    weights, bias = initialize(x.shape[1])
    previous_cost = None
    cost_history = []

    for _ in range(max_iterations):
        predictions = predict(x, weights, bias)
        cost = compute_cost(y, predictions)
        cost_history.append(cost)

        if previous_cost is not None and abs(previous_cost - cost) <= stopping_threshold:
            break

        bias, weights = update_parameters(
            x, y, predictions, bias, weights, learning_rate
        )
        previous_cost = cost

    return bias, weights, np.array(cost_history)


def cross_validation(x_folds, y_folds):
    train_accuracies = []
    test_accuracies = []

    for fold_index in range(len(x_folds)):
        x_train, x_test, y_train, y_test = train_test(
            fold_index, x_folds, y_folds
        )
        bias, weights, _ = run_gradient_descent(
            x_train, y_train, learning_rate=0.001, max_iterations=5000
        )

        train_predictions = (predict(x_train, weights, bias) > 0.5).astype(float)
        test_predictions = (predict(x_test, weights, bias) > 0.5).astype(float)
        train_accuracies.append(np.mean(train_predictions == y_train))
        test_accuracies.append(np.mean(test_predictions == y_test))

    print("Average training accuracy:", np.mean(train_accuracies))
    print("Average test accuracy:", np.mean(test_accuracies))


cross_validation(x_folds, y_folds)