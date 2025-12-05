#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore", message="PyTorch is not compiled with NCCL support")
from typing import Any

import os
import json
import sys
from datetime import datetime
import torch
import torch.nn as nn

print(
    "dataset        -sampling  -sim_type -seed - lr - decay - percentage - force - n_SGD - mu - n_clients"
)
print(sys.argv[1:])

dataset = sys.argv[1]
sampling = sys.argv[2]
sim_type = sys.argv[3]
seed = int(sys.argv[4])

lr = float(sys.argv[5])
decay = float(sys.argv[6])
p = float(sys.argv[7])
force = sys.argv[8] == "True"

# Try to read n_SGD from command line
try:
    n_SGD_cmd = int(sys.argv[9])   # value passed by user
except Exception:
    n_SGD_cmd = None               # no valid user input → allow auto mode

try:
    mu = float(sys.argv[10])
except:
    mu = 0.0
try:
    workers: Any = int(sys.argv[11])
except:
    workers = 50


def resolve_runtime_device():
    env_target = os.environ.get("FL_DEVICE")
    if env_target:
        try:
            requested = torch.device(env_target)
            if requested.type == "cuda" and not torch.cuda.is_available():
                print(f"Requested CUDA device '{env_target}' is unavailable, falling back to auto selection.")
            else:
                return requested
        except Exception as exc:
            print(f"Could not parse FL_DEVICE='{env_target}': {exc}. Falling back to auto selection.")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def resolve_visible_gpu_ids(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        return []

    total = torch.cuda.device_count()
    override = os.environ.get("FL_VISIBLE_GPUS")
    if override:
        resolved = []
        for part in override.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                idx = int(part)
            except ValueError:
                print(f"Ignoring invalid GPU id '{part}' in FL_VISIBLE_GPUS.")
                continue
            if 0 <= idx < total:
                resolved.append(idx)
            else:
                print(f"Ignoring GPU id '{idx}' (out of range 0-{total-1}).")
        resolved = sorted(set(resolved))
        if resolved:
            return resolved
        print("No valid GPU ids parsed from FL_VISIBLE_GPUS, falling back to all devices.")
    return list(range(total))


device = resolve_runtime_device()
gpu_ids = []
if device.type == "cuda":
    primary_gpu = device.index if device.index is not None else 0
    torch.cuda.set_device(primary_gpu)
    gpu_ids = resolve_visible_gpu_ids(device)
    if primary_gpu not in gpu_ids:
        gpu_ids = [primary_gpu] + [idx for idx in gpu_ids if idx != primary_gpu]
    gpu_names = []
    for gpu_idx in gpu_ids:
        try:
            gpu_names.append(f"[{gpu_idx}] {torch.cuda.get_device_name(gpu_idx)}")
        except Exception:
            gpu_names.append(f"[{gpu_idx}] Unknown CUDA device")
    print(f"Using device: cuda:{primary_gpu}")
    print(f"CUDA devices available: {torch.cuda.device_count()} | Active IDs: {gpu_ids}")
    print("CUDA inventory -> " + " | ".join(gpu_names))
else:
    print(f"Using device: {device}")
    gpu_names = []

if not gpu_ids and device.type == "cuda":
    gpu_ids = [device.index if device.index is not None else 0]

def describe_gpu_setup():
    if device.type != "cuda":
        return "CPU execution"
    if len(gpu_ids) == 1:
        return f"Single GPU cuda:{gpu_ids[0]} ({gpu_names[0] if gpu_names else 'unknown'})"
    return f"DataParallel across GPUs {gpu_ids} ({' | '.join(gpu_names)})"

# If user provided a valid positive value, use it
if n_SGD_cmd is not None and n_SGD_cmd > 0:
    n_SGD = n_SGD_cmd
else:
    # Otherwise use the automated adaptive version
    from py_func.hyperparams import compute_fair_nSGD
    n_SGD = compute_fair_nSGD(n_clients=workers, E=3, batch_size=64)

"""GET THE HYPERPARAMETERS"""
from py_func.hyperparams import get_hyperparams


n_iter, batch_size, meas_perf_period = get_hyperparams(dataset, n_SGD)
print("number of clients: ", workers)
print("batch size: ", batch_size)
print("number of iterations", n_iter)
print("batch size", batch_size)
print("percentage of sampled clients", p)
print("number of mini-batch local updates", n_SGD)
print("metric_period", meas_perf_period)
print("regularization term", mu)

"""NAME UNDER WHICH THE EXPERIMENT'S VARIABLES WILL BE SAVED"""
from py_func.hyperparams import get_file_name

file_name = get_file_name(
    dataset, sampling, sim_type, seed, n_SGD, lr, decay, p, mu
)
print(file_name)

"""GET THE DATASETS USED FOR THE FL TRAINING"""
from py_func.read_db import get_dataloaders

list_dls_train, list_dls_test = get_dataloaders(dataset, batch_size, n_clients=workers)

"""NUMBER OF SAMPLED CLIENTS"""
n_sampled = int(p * len(list_dls_train))
n_clients = len(list_dls_train)
print("number fo sampled clients", n_sampled)

"""SETUP LOGGING DIRECTORIES"""


def setup_logging_paths(sampling, n_clients):
    """Create cascading directory structure for logs and records"""
    # Base directories
    log_base = f"{sampling}"
    json_base = f"{sampling}_json"

    # Client folder name
    client_folder = f"{n_clients}CLS"

    # Full paths
    log_dir = os.path.join(log_base, client_folder)
    json_dir = os.path.join(json_base, client_folder)

    # Create directories
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    # Generate unique filenames with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"log_{timestamp}.txt")
    json_file = os.path.join(json_dir, "record_record.json")

    return log_file, json_file


log_file_path, json_file_path = setup_logging_paths(sampling, n_clients)

print(f"Log file: {log_file_path}")
print(f"JSON file: {json_file_path}")

"""CUSTOM LOGGER CLASS"""


class ExperimentLogger:
    def __init__(self, log_path, json_path):
        self.log_path = log_path
        self.json_path = json_path
        self.records = {}

        # Initialize log file with experiment info
        with open(self.log_path, 'w') as f:
            f.write(f"=== Federated Learning Experiment ===\n")
            f.write(f"Timestamp: {datetime.now()}\n")
            f.write(f"Dataset: {dataset}\n")
            f.write(f"Sampling: {sampling}\n")
            f.write(f"Similarity Type: {sim_type}\n")
            f.write(f"Seed: {seed}\n")
            f.write(f"Learning Rate: {lr}\n")
            f.write(f"Decay: {decay}\n")
            f.write(f"Sampling Percentage: {p}\n")
            f.write(f"Number of Clients: {n_clients}\n")
            f.write(f"Number of Sampled Clients: {n_sampled}\n")
            f.write(f"Local SGD Steps: {n_SGD}\n")
            f.write(f"Regularization (mu): {mu}\n")
            f.write(f"Total Iterations: {n_iter}\n")
            f.write(f"======================================\n\n")

    def log(self, message):
        """Log message to both console and file"""
        print(message)
        with open(self.log_path, 'a') as f:
            f.write(message + '\n')

    def log_round_start(self, round_num):
        """Log the start of a round"""
        self.log(f"\n--- Round {round_num} ---")

    def log_chosen_clients(self, round_num, client_ids):
        """Log chosen clients for a round"""
        client_ids_str = ', '.join(map(str, sorted(client_ids)))
        self.log(f"chosen round {round_num} workers {{{client_ids_str}}}")

    def log_family_assignments(self, family_dict, round_num):
        """Log family/cluster assignments"""
        # Convert dict to string format expected by regex
        dict_str = str(family_dict)
        self.log(f"new family assignments dict {dict_str} added by the graph algo")

    def log_cluster_count(self, round_num, n_clusters):
        """Log number of clusters/families at this round"""
        self.log(f"round {round_num} number of families: {n_clusters}")

    def log_round_metrics(self, round_num, test_duration, test_loss, test_accuracy):
        """Log round metrics in the expected format"""
        # Add to JSON records
        self.records[str(round_num)] = {
            "test_duration": test_duration,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        }

        # Log in text format (accuracy as percentage for regex compatibility)
        accuracy_pct = test_accuracy * 100
        self.log(f"round: {round_num}, loss:{test_loss:.6f}, accuracy:{accuracy_pct:.2f}%")

    def log_training_time(self, total_time):
        """Log total training time"""
        self.log(f"\ntraining took {total_time:.4f} seconds")

    def save_json_records(self):
        """Save all records to JSON file"""
        with open(self.json_path, 'w') as f:
            json.dump(self.records, f, indent=2)
        self.log(f"\nRecords saved to {self.json_path}")


# Create logger instance
logger = ExperimentLogger(log_file_path, json_file_path)
logger.log(f"Device configuration: {describe_gpu_setup()}")
if device.type == "cuda" and len(gpu_ids) > 1:
    logger.log(f"Visible CUDA ids: {gpu_ids}")

"""LOAD THE INTIAL GLOBAL MODEL"""
from py_func.create_model import load_model
from py_func.cifar10_model import DenseNet40

if dataset.startswith("CIFAR"):
    model_0 = DenseNet40(num_classes=10, channels=3, seed=0)
else:
    model_0 = load_model(dataset, seed)

model_0 = model_0.to(device)
if device.type == "cuda" and len(gpu_ids) > 1:
    model_0 = nn.DataParallel(model_0, device_ids=gpu_ids, output_device=gpu_ids[0])
    logger.log("Enabled DataParallel for the global model")
logger.log(f"Model architecture:\n{model_0}")

"""FEDAVG with random sampling"""
if sampling == "random" and (
        not os.path.exists(f"saved_exp_info/acc/{file_name}.pkl") or force
):
    from py_func.FedProx import FedProx_sampling_random

    FedProx_sampling_random(
        model_0,
        n_sampled,
        list_dls_train,
        list_dls_test,
        n_iter,
        n_SGD,
        lr,
        file_name,
        decay,
        meas_perf_period,
        mu,
        logger=logger,  # Pass logger
        device=device,
    )

"""Run FEDAVG with clustered sampling"""
if (sampling == "clustered_1" or sampling == "clustered_2") and (
        not os.path.exists(f"saved_exp_info/acc/{file_name}.pkl") or force
):
    from py_func.enhanced_FedProx import FedProx_clustered_sampling

    FedProx_clustered_sampling(
        sampling,
        model_0,
        n_sampled,
        list_dls_train,
        list_dls_test,
        n_iter,
        n_SGD,
        lr,
        file_name,
        sim_type,
        0,
        decay,
        meas_perf_period,
        mu,
        logger=logger,  # Pass logger
        device=device,
    )

"""RUN FEDAVG with perfect sampling for MNIST-shard"""
if (
        sampling == "perfect"
        and dataset == "MNIST_shard"
        and (not os.path.exists(f"saved_exp_info/acc/{file_name}.pkl") or force)
):
    from py_func.enhanced_FedProx import FedProx_sampling_target

    FedProx_sampling_target(
        model_0,
        n_sampled,
        list_dls_train,
        list_dls_test,
        n_iter,
        n_SGD,
        lr,
        file_name,
        decay,
        mu,
        logger=logger,  # Pass logger
        device=device,
    )

"""RUN FEDAVG with its original sampling scheme sampling clients uniformly"""
if sampling == "FedAvg" and (
        not os.path.exists(f"saved_exp_info/acc/{file_name}.pkl") or force
):
    from py_func.enhanced_FedProx import FedProx_FedAvg_sampling

    FedProx_FedAvg_sampling(
        model_0,
        n_sampled,
        list_dls_train,
        list_dls_test,
        n_iter,
        n_SGD,
        lr,
        file_name,
        decay,
        meas_perf_period,
        mu,
        logger=logger,  # Pass logger
        device=device,
    )

logger.log("\nEXPERIMENT IS FINISHED")
logger.save_json_records()