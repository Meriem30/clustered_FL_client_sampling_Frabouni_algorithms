#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
from copy import deepcopy
from datetime import datetime
import random
import time

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_device(device=None):
    if device is None:
        return DEFAULT_DEVICE
    if isinstance(device, str):
        return torch.device(device)
    return device


def _move_batch_to_device(features, labels, device):
    features = features.to(device, non_blocking=True)
    labels = labels.to(device=device, dtype=torch.long, non_blocking=True)
    return features, labels


def _state_dict(model):
    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def _save_model(model, path):
    torch.save(_state_dict(model), path)


def set_to_zero_model_weights(model):
    """Set all the parameters of a model to 0"""

    for layer_weigths in model.parameters():
        layer_weigths.data.sub_(layer_weigths.data)


def FedAvg_agregation_process(model, clients_models_hist: list, weights: list):
    """Creates the new model of a given iteration with the models of the other
    clients"""

    new_model = deepcopy(model)
    set_to_zero_model_weights(new_model)

    for k, client_hist in enumerate(clients_models_hist):

        for idx, layer_weights in enumerate(new_model.parameters()):
            contribution = client_hist[idx].data * weights[k]
            layer_weights.data.add_(contribution)

    return new_model


def FedAvg_agregation_process_for_FA_sampling(
        model, clients_models_hist: list, weights: list
):
    """Creates the new model of a given iteration with the models of the other
    clients"""

    new_model = deepcopy(model)

    for layer_weigths in new_model.parameters():
        layer_weigths.data.sub_(sum(weights) * layer_weigths.data)

    for k, client_hist in enumerate(clients_models_hist):

        for idx, layer_weights in enumerate(new_model.parameters()):
            contribution = client_hist[idx].data * weights[k]
            layer_weights.data.add_(contribution)

    return new_model


def accuracy_dataset(model, dataset, device=None):
    """Compute the accuracy of `model` on `dataset`"""

    device = _resolve_device(device)
    model = model.to(device)
    was_training = model.training
    model.eval()

    correct = 0

    with torch.no_grad():
        for features, labels in dataset:
            features, labels = _move_batch_to_device(features, labels, device)
            predictions = model(features)
            _, predicted = predictions.max(1, keepdim=True)
            correct += torch.sum(predicted.view(-1, 1) == labels.view(-1, 1)).item()

    model.train(was_training)
    accuracy = 100 * correct / len(dataset.dataset)

    return accuracy


def loss_dataset(model, train_data, loss_f, device=None):
    """Compute the loss of `model` on `train_data`"""

    device = _resolve_device(device)
    model = model.to(device)
    was_training = model.training
    model.eval()

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for features, labels in train_data:
            features, labels = _move_batch_to_device(features, labels, device)
            predictions = model(features)
            total_loss += loss_f(predictions, labels).item()
            n_batches += 1

    model.train(was_training)
    if n_batches == 0:
        return 0.0

    return total_loss / n_batches


def loss_classifier(predictions, labels):
    # Cross-platform fix: ensure labels are Long type
    labels = labels.long()

    criterion = nn.CrossEntropyLoss()
    return criterion(predictions, labels)


def n_params(model):
    """return the number of parameters in the model"""

    n_params = sum(
        [
            np.prod([tensor.size()[k] for k in range(len(tensor.size()))])
            for tensor in list(model.parameters())
        ]
    )

    return n_params


def difference_models_norm_2(model_1, model_2):
    """Return the norm 2 difference between the two model parameters"""

    tensor_1 = list(model_1.parameters())
    tensor_2 = list(model_2.parameters())

    norm = sum(
        [
            torch.sum((tensor_1[i] - tensor_2[i]) ** 2)
            for i in range(len(tensor_1))
        ]
    )

    return norm


def local_learning(model, mu: float, optimizer, train_data, n_SGD: int, loss_f, device=None):
    device = _resolve_device(device)
    model.to(device)
    model.train()
    model_0 = deepcopy(model).to(device)

    for _ in range(n_SGD):
        features, labels = next(iter(train_data))
        features, labels = _move_batch_to_device(features, labels, device)

        optimizer.zero_grad()

        predictions = model(features)

        batch_loss = loss_f(predictions, labels)
        batch_loss += mu / 2 * difference_models_norm_2(model, model_0)

        batch_loss.backward()
        optimizer.step()


import pickle


def save_pkl(dictionnary, directory, file_name):
    """Save the dictionnary in the directory under the file_name with pickle"""
    with open(f"saved_exp_info/{directory}/{file_name}.pkl", "wb") as output:
        pickle.dump(dictionnary, output)


def evaluate_model_with_timing(model, testing_sets, weights, loss_f, device=None):
    """
    Evaluate model on test datasets with timing
    Returns: (test_duration, test_loss, test_accuracy)
    """
    device = _resolve_device(device)
    model = model.to(device)
    test_start = time.time()

    K = len(testing_sets)
    acc_list = np.zeros(K)
    loss_list = np.zeros(K)

    for k, dl in enumerate(testing_sets):
        acc_list[k] = accuracy_dataset(model, dl, device=device)
        loss_list[k] = loss_dataset(model, dl, loss_f, device=device)

    test_loss = np.dot(weights, loss_list)
    test_accuracy = np.dot(weights, acc_list) / 100.0  # Convert to fraction
    test_duration = time.time() - test_start

    return test_duration, test_loss, test_accuracy


def FedProx_sampling_random(
        model,
        n_sampled,
        training_sets: list,
        testing_sets: list,
        n_iter: int,
        n_SGD: int,
        lr,
        file_name: str,
        decay=1,
        metric_period=1,
        mu=0,
        logger=None,
        device=None,
):
    """all the clients are considered in this implementation of FedProx
    Parameters:
        - `model`: common structure used by the clients and the server
        - `training_sets`: list of the training sets. At each index is the
            trainign set of client "index"
        - `n_iter`: number of iterations the server will run
        - `testing_set`: list of the testing sets. If [], then the testing
            accuracy is not computed
        - `mu`: regularixation term for FedProx. mu=0 for FedAvg
        - `epochs`: number of epochs each client is running
        - `lr`: learning rate of the optimizer
        - `decay`: to change the learning rate at each iteration
        - `logger`: ExperimentLogger instance for logging

    returns :
        - `model`: the final global model
    """

    # Start timing
    start_time = time.time()

    device = _resolve_device(device)
    model = model.to(device)

    loss_f = loss_classifier

    K = len(training_sets)  # number of clients
    n_samples = np.array([len(db.dataset) for db in training_sets])
    weights = n_samples / np.sum(n_samples)

    log_msg = f"Clients' weights: {weights}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    loss_hist = np.zeros((n_iter + 1, K))
    acc_hist = np.zeros((n_iter + 1, K))

    for k, dl in enumerate(training_sets):
        loss_hist[0, k] = loss_dataset(model, dl, loss_f, device=device)
        acc_hist[0, k] = accuracy_dataset(model, dl, device=device)

    # LOSS AND ACCURACY OF THE INITIAL MODEL
    server_loss = np.dot(weights, loss_hist[0])
    server_acc = np.dot(weights, acc_hist[0])

    log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Test Accuracy: {server_acc}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    sampled_clients_hist = np.zeros((n_iter, K)).astype(int)

    for i in range(n_iter):

        if logger:
            logger.log_round_start(i + 1)

        clients_params = []

        np.random.seed(i)
        sampled_clients = np.random.choice(
            K, size=n_sampled, replace=True, p=weights
        )

        # Log chosen clients
        if logger:
            unique_clients = list(set(sampled_clients))
            logger.log_chosen_clients(i + 1, unique_clients)

        for k in sampled_clients:
            local_model = deepcopy(model).to(device)
            local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

            local_learning(
                local_model,
                mu,
                local_optimizer,
                training_sets[k],
                n_SGD,
                loss_f,
                device=device,
            )

            # GET THE PARAMETER TENSORS OF THE MODEL
            list_params = list(local_model.parameters())
            list_params = [tens_param.detach() for tens_param in list_params]
            clients_params.append(list_params)

            sampled_clients_hist[i, k] = 1

        # CREATE THE NEW GLOBAL MODEL
        model = FedAvg_agregation_process(
            deepcopy(model), clients_params, weights=[1 / n_sampled] * n_sampled
        )

        if i % metric_period == 0 or i == n_iter - 1:
            # COMPUTE THE LOSS/ACCURACY OF THE DIFFERENT CLIENTS WITH THE NEW MODEL
            for k, dl in enumerate(training_sets):
                loss_hist[i + 1, k] = loss_dataset(model, dl, loss_f, device=device)

            for k, dl in enumerate(testing_sets):
                acc_hist[i + 1, k] = accuracy_dataset(model, dl, device=device)

            server_loss = np.dot(weights, loss_hist[i + 1])
            server_acc = np.dot(weights, acc_hist[i + 1])

            # Evaluate with timing for logger
            test_duration, test_loss, test_accuracy = evaluate_model_with_timing(
                model, testing_sets, weights, loss_f, device=device
            )

            if logger:
                logger.log_round_metrics(i + 1, test_duration, test_loss, test_accuracy)

            log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: {i + 1} Loss: {server_loss} Server Test Accuracy: {server_acc}"
            if logger:
                logger.log(log_msg)
            else:
                print(log_msg)

        # DECREASING THE LEARNING RATE AT EACH SERVER ITERATION
        lr *= decay

    # End timing
    total_time = time.time() - start_time
    if logger:
        logger.log_training_time(total_time)

    # SAVE THE DIFFERENT TRAINING HISTORY
    save_pkl(loss_hist, "loss", file_name)
    save_pkl(acc_hist, "acc", file_name)
    save_pkl(sampled_clients_hist, "sampled_clients", file_name)

    _save_model(model, f"saved_exp_info/final_model/{file_name}.pth")

    return model, loss_hist, acc_hist


def FedProx_clustered_sampling(
        sampling: str,
        model,
        n_sampled: int,
        training_sets: list,
        testing_sets: list,
        n_iter: int,
        n_SGD: int,
        lr: float,
        file_name: str,
        sim_type: str,
        iter_FP=0,
        decay=1.0,
        metric_period=1,
        mu=0.0,
        logger=None,
        device=None,
):
    """all the clients are considered in this implementation of FedProx
    Parameters:
        - `model`: common structure used by the clients and the server
        - `training_sets`: list of the training sets. At each index is the
            trainign set of client "index"
        - `n_iter`: number of iterations the server will run
        - `testing_set`: list of the testing sets. If [], then the testing
            accuracy is not computed
        - `mu`: regularixation term for FedProx. mu=0 for FedAvg
        - `epochs`: number of epochs each client is running
        - `lr`: learning rate of the optimizer
        - `decay`: to change the learning rate at each iteration
        - `logger`: ExperimentLogger instance for logging

    returns :
        - `model`: the final global model
    """

    # Start timing
    start_time = time.time()

    device = _resolve_device(device)
    model = model.to(device)

    from scipy.cluster.hierarchy import linkage
    from py_func.clustering_enhanced import get_matrix_similarity_from_grads

    if sampling == "clustered_2":
        from py_func.clustering_enhanced import get_clusters_with_alg2
    from py_func.clustering_enhanced import sample_clients

    loss_f = loss_classifier

    # Variables initialization
    K = len(training_sets)  # number of clients
    n_samples = np.array([len(db.dataset) for db in training_sets])
    weights = n_samples / np.sum(n_samples)

    log_msg = f"Clients' weights: {weights}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    loss_hist = np.zeros((n_iter + 1, K))
    acc_hist = np.zeros((n_iter + 1, K))

    for k, dl in enumerate(training_sets):
        loss_hist[0, k] = loss_dataset(model, dl, loss_f, device=device)
        acc_hist[0, k] = accuracy_dataset(model, dl, device=device)

    # LOSS AND ACCURACY OF THE INITIAL MODEL
    server_loss = np.dot(weights, loss_hist[0])
    server_acc = np.dot(weights, acc_hist[0])

    log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Test Accuracy: {server_acc}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    sampled_clients_hist = np.zeros((n_iter, K)).astype(int)

    # INITILIZATION OF THE GRADIENT HISTORY AS A LIST OF 0
    family_dict = None  # Initialize family dict

    if sampling == "clustered_1":
        from py_func.clustering_enhanced import get_clusters_with_alg1

        distri_clusters, family_dict = get_clusters_with_alg1(n_sampled, weights, logger=logger)

        if logger:
            n_families = len(set(family_dict.values()))
            logger.log_family_assignments(family_dict, 0)
            logger.log_cluster_count(0, n_families)

    elif sampling == "clustered_2":
        from py_func.clustering_enhanced import get_gradients

        model_cpu = deepcopy(model).to("cpu")
        gradients = get_gradients(sampling, model_cpu, [model_cpu] * K)

    for i in range(n_iter):

        if logger:
            logger.log_round_start(i + 1)

        previous_global_model = deepcopy(model).to("cpu")

        clients_params = []
        clients_models = []
        sampled_clients_for_grad = []

        if i < iter_FP:
            if logger:
                logger.log("MD sampling")
            else:
                print("MD sampling")

            np.random.seed(i)
            sampled_clients = np.random.choice(
                K, size=n_sampled, replace=True, p=weights
            )

            # Log chosen clients
            if logger:
                unique_clients = list(set(sampled_clients))
                logger.log_chosen_clients(i + 1, unique_clients)
                if family_dict is not None:
                    logger.log_family_assignments(family_dict, i + 1)

            for k in sampled_clients:
                local_model = deepcopy(model).to(device)
                local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

                local_learning(
                    local_model,
                    mu,
                    local_optimizer,
                    training_sets[k],
                    n_SGD,
                    loss_f,
                    device=device,
                )

                # SAVE THE LOCAL MODEL TRAINED
                list_params = list(local_model.parameters())
                list_params = [
                    tens_param.detach() for tens_param in list_params
                ]
                clients_params.append(list_params)
                clients_models.append(deepcopy(local_model).to("cpu"))

                sampled_clients_for_grad.append(k)
                sampled_clients_hist[i, k] = 1

        else:
            if sampling == "clustered_2":

                # GET THE CLIENTS' SIMILARITY MATRIX
                sim_matrix = get_matrix_similarity_from_grads(
                    gradients, distance_type=sim_type
                )

                # GET THE DENDROGRAM TREE ASSOCIATED
                linkage_matrix = linkage(sim_matrix, "ward")

                distri_clusters, family_dict = get_clusters_with_alg2(
                    linkage_matrix, n_sampled, weights, logger=logger
                )

                if logger:
                    n_families = len(set(family_dict.values()))
                    logger.log_family_assignments(family_dict, i + 1)
                    logger.log_cluster_count(i + 1, n_families)

            sampled_clients_list = sample_clients(distri_clusters, logger=logger, round_num=i + 1)

            for k in sampled_clients_list:
                local_model = deepcopy(model).to(device)
                local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

                local_learning(
                    local_model,
                    mu,
                    local_optimizer,
                    training_sets[k],
                    n_SGD,
                    loss_f,
                    device=device,
                )

                # SAVE THE LOCAL MODEL TRAINED
                list_params = list(local_model.parameters())
                list_params = [
                    tens_param.detach() for tens_param in list_params
                ]
                clients_params.append(list_params)
                clients_models.append(deepcopy(local_model).to("cpu"))

                sampled_clients_for_grad.append(k)
                sampled_clients_hist[i, k] = 1

        # CREATE THE NEW GLOBAL MODEL AND SAVE IT
        model = FedAvg_agregation_process(
            deepcopy(model), clients_params, weights=[1 / n_sampled] * n_sampled
        )

        # COMPUTE THE LOSS/ACCURACY OF THE DIFFERENT CLIENTS WITH THE NEW MODEL
        if i % metric_period == 0 or i == n_iter - 1:

            for k, dl in enumerate(training_sets):
                loss_hist[i + 1, k] = loss_dataset(model, dl, loss_f, device=device)

            for k, dl in enumerate(testing_sets):
                acc_hist[i + 1, k] = accuracy_dataset(model, dl, device=device)

            server_loss = np.dot(weights, loss_hist[i + 1])
            server_acc = np.dot(weights, acc_hist[i + 1])

            # Evaluate with timing for logger
            test_duration, test_loss, test_accuracy = evaluate_model_with_timing(
                model, testing_sets, weights, loss_f, device=device
            )

            if logger:
                logger.log_round_metrics(i + 1, test_duration, test_loss, test_accuracy)

            log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: {i + 1} Loss: {server_loss} Server Test Accuracy: {server_acc}"
            if logger:
                logger.log(log_msg)
            else:
                print(log_msg)

        # UPDATE THE HISTORY OF LATEST GRADIENT
        if sampling == "clustered_2":
            from py_func.clustering_enhanced import get_gradients
            gradients_i = get_gradients(
                sampling, previous_global_model, clients_models
            )
            for idx, gradient in zip(sampled_clients_for_grad, gradients_i):
                gradients[idx] = gradient

        lr *= decay

    # End timing
    total_time = time.time() - start_time
    if logger:
        logger.log_training_time(total_time)

    # SAVE THE DIFFERENT TRAINING HISTORY
    save_pkl(loss_hist, "loss", file_name)
    save_pkl(acc_hist, "acc", file_name)
    save_pkl(sampled_clients_hist, "sampled_clients", file_name)

    _save_model(model, f"saved_exp_info/final_model/{file_name}.pth")

    return model, loss_hist, acc_hist


def FedProx_sampling_target(
        model,
        n_sampled: int,
        training_sets: list,
        testing_sets: list,
        n_iter: int,
        n_SGD: int,
        lr,
        file_name: str,
        decay=1,
        mu=0,
        logger=None,
        device=None,
):
    """all the clients are considered in this implementation of FedProx
    Parameters:
        - `model`: common structure used by the clients and the server
        - `training_sets`: list of the training sets. At each index is the
            trainign set of client "index"
        - `n_iter`: number of iterations the server will run
        - `testing_set`: list of the testing sets. If [], then the testing
            accuracy is not computed
        - `mu`: regularixation term for FedProx. mu=0 for FedAvg
        - `epochs`: number of epochs each client is running
        - `lr`: learning rate of the optimizer
        - `decay`: to change the learning rate at each iteration
        - `logger`: ExperimentLogger instance for logging

    returns :
        - `model`: the final global model
    """

    # Start timing
    start_time = time.time()

    device = _resolve_device(device)
    model = model.to(device)

    loss_f = loss_classifier

    # Variables initialization
    n_samples = sum([len(db.dataset) for db in training_sets])
    weights = [len(db.dataset) / n_samples for db in training_sets]
    weights_array = np.array(weights)

    log_msg = f"Clients' weights: {weights}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    loss_hist = [
        [
            loss_dataset(model, dl, loss_f, device=device)
            for dl in training_sets
        ]
    ]
    acc_hist = [[accuracy_dataset(model, dl, device=device) for dl in testing_sets]]
    server_hist = [
        [tens_param.detach().cpu().numpy() for tens_param in list(model.parameters())]
    ]
    models_hist = []
    sampled_clients_hist = []

    server_loss = sum(
        [weights[i] * loss_hist[-1][i] for i in range(len(weights))]
    )
    server_acc = sum(
        [weights[i] * acc_hist[-1][i] for i in range(len(weights))]
    )

    log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Server Test Accuracy: {server_acc}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    for i in range(n_iter):

        if logger:
            logger.log_round_start(i + 1)

        clients_params = []
        clients_models = []
        sampled_clients_i = []

        for j in range(n_sampled):
            k = j * 10 + np.random.randint(10)

            local_model = deepcopy(model).to(device)
            local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

            local_learning(
                local_model,
                mu,
                local_optimizer,
                training_sets[k],
                n_SGD,
                loss_f,
                device=device,
            )

            # GET THE PARAMETER TENSORS OF THE MODEL
            list_params = list(local_model.parameters())
            list_params = [tens_param.detach() for tens_param in list_params]
            clients_params.append(list_params)
            clients_models.append(deepcopy(local_model).to("cpu"))

            sampled_clients_i.append(k)

        # Log chosen clients
        if logger:
            logger.log_chosen_clients(i + 1, sampled_clients_i)

        # CREATE THE NEW GLOBAL MODEL
        model = FedAvg_agregation_process(
            deepcopy(model), clients_params, weights=[1 / n_sampled] * n_sampled
        )
        models_hist.append(clients_models)

        # COMPUTE THE LOSS/ACCURACY OF THE DIFFERENT CLIENTS WITH THE NEW MODEL
        loss_hist += [
            [
                loss_dataset(model, dl, loss_f, device=device)
                for dl in training_sets
            ]
        ]
        acc_hist += [[accuracy_dataset(model, dl, device=device) for dl in testing_sets]]

        server_loss = sum(
            [weights[i] * loss_hist[-1][i] for i in range(len(weights))]
        )
        server_acc = sum(
            [weights[i] * acc_hist[-1][i] for i in range(len(weights))]
        )

        # Evaluate with timing for logger
        test_duration, test_loss, test_accuracy = evaluate_model_with_timing(
            model, testing_sets, weights_array, loss_f, device=device
        )

        if logger:
            logger.log_round_metrics(i + 1, test_duration, test_loss, test_accuracy)

        log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: {i + 1} Loss: {server_loss} Server Test Accuracy: {server_acc}"
        if logger:
            logger.log(log_msg)
        else:
            print(log_msg)

        server_hist.append(deepcopy(model).to("cpu"))

        sampled_clients_hist.append(sampled_clients_i)

        # DECREASING THE LEARNING RATE AT EACH SERVER ITERATION
        lr *= decay

    # End timing
    total_time = time.time() - start_time
    if logger:
        logger.log_training_time(total_time)

    # SAVE THE DIFFERENT TRAINING HISTORY
    save_pkl(loss_hist, "loss", file_name)
    save_pkl(acc_hist, "acc", file_name)
    save_pkl(sampled_clients_hist, "sampled_clients", file_name)

    _save_model(model, f"saved_exp_info/final_model/{file_name}.pth")

    return model, loss_hist, acc_hist


"""def FedProx_FedAvg_sampling(
        model,
        n_sampled,
        training_sets: list,
        testing_sets: list,
        n_iter: int,
        n_SGD: int,
        lr,
        file_name: str,
        decay=1,
        metric_period=1,
        mu=0,
        logger=None,
):
    """"""all the clients are considered in this implementation of FedProx
    Parameters:
        - `model`: common structure used by the clients and the server
        - `training_sets`: list of the training sets. At each index is the
            trainign set of client "index"
        - `n_iter`: number of iterations the server will run
        - `testing_set`: list of the testing sets. If [], then the testing
            accuracy is not computed
        - `mu`: regularixation term for FedProx. mu=0 for FedAvg
        - `epochs`: number of epochs each client is running
        - `lr`: learning rate of the optimizer
        - `decay`: to change the learning rate at each iteration
        - `logger`: ExperimentLogger instance for logging

    returns :
        - `model`: the final global model
    """"""

    # Start timing
    start_time = time.time()

    loss_f = loss_classifier

    K = len(training_sets)  # number of clients
    n_samples = np.array([len(db.dataset) for db in training_sets])
    weights = n_samples / np.sum(n_samples)

    log_msg = f"Clients' weights: {weights}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    loss_hist = np.zeros((n_iter + 1, K))
    acc_hist = np.zeros((n_iter + 1, K))

    for k, dl in enumerate(training_sets):
        loss_hist[0, k] = float(loss_dataset(model, dl, loss_f).detach())
        acc_hist[0, k] = accuracy_dataset(model, dl)

    # LOSS AND ACCURACY OF THE INITIAL MODEL
    server_loss = np.dot(weights, loss_hist[0])
    server_acc = np.dot(weights, acc_hist[0])

    log_msg = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Test Accuracy: {server_acc}"
    if logger:
        logger.log(log_msg)
    else:
        print(log_msg)

    sampled_clients_hist = np.zeros((n_iter, K)).astype(int)

    for i in range(n_iter):

        if logger:
            logger.log_round_start(i + 1)

        clients_params = []

        np.random.seed(i)
        sampled_clients = random.sample([x for x in range(K)], n_sampled)

        log_msg = f"sampled clients {sampled_clients}"
        if logger:
            logger.log(log_msg)
            logger.log_chosen_clients(i + 1, sampled_clients)
        else:
            print(log_msg)

        for k in sampled_clients:
            local_model = deepcopy(model)
            local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

            local_learning(
                local_model,
                mu,
                local_optimizer,
                training_sets[k],
                n_SGD,
                loss_f,
            )

            # GET THE PARAMETER TENSORS OF THE MODEL
            list_params = list(local_model.parameters())
            list_params = [tens_param.detach() for tens_param in list_params]
            clients_params.append(list_params)

            sampled_clients_hist[i, k] = 1

        # CREATE THE NEW GLOBAL MODEL
        model = FedAvg_agregation_process_for_FA_sampling(
            deepcopy(model),
            clients_params,
            weights=[weights[client] for
"""


def FedProx_FedAvg_sampling(
        model,
        n_sampled,
        training_sets: list,
        testing_sets: list,
        n_iter: int,
        n_SGD: int,
        lr,
        file_name: str,
        decay=1,
        metric_period=1,
        mu=0,
        logger=None,
        device=None,
):
    """all the clients are considered in this implementation of FedProx
    Parameters:
        - `model`: common structure used by the clients and the server
        - `training_sets`: list of the training sets. At each index is the
            trainign set of client "index"
        - `n_iter`: number of iterations the server will run
        - `testing_set`: list of the testing sets. If [], then the testing
            accuracy is not computed
        - `mu`: regularixation term for FedProx. mu=0 for FedAvg
        - `epochs`: number of epochs each client is running
        - `lr`: learning rate of the optimizer
        - `decay`: to change the learning rate at each iteration
        - `logger`: ExperimentLogger instance for logging

    returns :
        - `model`: the final global model
    """

    import time  # ADD TIME IMPORT

    # START TIMING
    start_time = time.time()

    device = _resolve_device(device)
    model = model.to(device)

    loss_f = loss_classifier

    K = len(training_sets)  # number of clients
    n_samples = np.array([len(db.dataset) for db in training_sets])
    weights = n_samples / np.sum(n_samples)

    # LOG OR PRINT WEIGHTS
    if logger:
        logger.log(f"Clients' weights: {weights}")
    else:
        print("Clients' weights:", weights)

    loss_hist = np.zeros((n_iter + 1, K))
    acc_hist = np.zeros((n_iter + 1, K))

    for k, dl in enumerate(training_sets):
        loss_hist[0, k] = loss_dataset(model, dl, loss_f, device=device)
        acc_hist[0, k] = accuracy_dataset(model, dl, device=device)

    # LOSS AND ACCURACY OF THE INITIAL MODEL
    server_loss = np.dot(weights, loss_hist[0])
    server_acc = np.dot(weights, acc_hist[0])

    # LOG OR PRINT INITIAL METRICS
    if logger:
        logger.log(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Test Accuracy: {server_acc}")
    else:
        print(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: 0 Loss: {server_loss} Test Accuracy: {server_acc}")

    sampled_clients_hist = np.zeros((n_iter, K)).astype(int)

    for i in range(n_iter):

        # LOG ROUND START
        if logger:
            logger.log_round_start(i + 1)

        clients_params = []

        np.random.seed(i)
        sampled_clients = random.sample([x for x in range(K)], n_sampled)

        # LOG CHOSEN CLIENTS
        if logger:
            logger.log_chosen_clients(i + 1, sampled_clients)
        else:
            print("sampled clients", sampled_clients)

        for k in sampled_clients:
            local_model = deepcopy(model).to(device)
            local_optimizer = optim.SGD(local_model.parameters(), lr=lr)

            local_learning(
                local_model,
                mu,
                local_optimizer,
                training_sets[k],
                n_SGD,
                loss_f,
                device=device,
            )

            # GET THE PARAMETER TENSORS OF THE MODEL
            list_params = list(local_model.parameters())
            list_params = [tens_param.detach() for tens_param in list_params]
            clients_params.append(list_params)

            sampled_clients_hist[i, k] = 1

        # CREATE THE NEW GLOBAL MODEL
        model = FedAvg_agregation_process_for_FA_sampling(
            deepcopy(model),
            clients_params,
            weights=[weights[client] for client in sampled_clients],
        )

        if i % metric_period == 0 or i == n_iter - 1:  # ALSO LOG LAST ITERATION
            # COMPUTE THE LOSS/ACCURACY OF THE DIFFERENT CLIENTS WITH THE NEW MODEL
            test_start = time.time()  # START TEST TIMING

            for k, dl in enumerate(training_sets):
                loss_hist[i + 1, k] = loss_dataset(model, dl, loss_f, device=device)

            for k, dl in enumerate(testing_sets):
                acc_hist[i + 1, k] = accuracy_dataset(model, dl, device=device)

            server_loss = np.dot(weights, loss_hist[i + 1])
            server_acc = np.dot(weights, acc_hist[i + 1])

            test_duration = time.time() - test_start  # END TEST TIMING

            # LOG METRICS
            if logger:
                # Convert accuracy from percentage to [0,1] range for JSON
                test_accuracy = server_acc / 100.0
                logger.log_round_metrics(i + 1, test_duration, float(server_loss), test_accuracy)
            else:
                print(
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ====> i: {i + 1} Loss: {server_loss} Server Test Accuracy: {server_acc}")

        # DECREASING THE LEARNING RATE AT EACH SERVER ITERATION
        lr *= decay

    # END TIMING AND LOG
    total_time = time.time() - start_time
    if logger:
        logger.log_training_time(total_time)

    # SAVE THE DIFFERENT TRAINING HISTORY
    save_pkl(loss_hist, "loss", file_name)
    save_pkl(acc_hist, "acc", file_name)
    save_pkl(sampled_clients_hist, "sampled_clients", file_name)

    _save_model(model, f"saved_exp_info/final_model/{file_name}.pth")

    return model, loss_hist, acc_hist