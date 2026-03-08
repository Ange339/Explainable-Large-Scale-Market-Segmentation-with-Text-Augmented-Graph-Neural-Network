import os
import sys
import logging
import pathlib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import yaml
import pprint
import time
import itertools
import subprocess
import copy
from collections import Counter, defaultdict
from tqdm import trange

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch import optim

import matplotlib.pyplot as plt



######
ISDEBUG = False
OUT_DIR = './Exp1_ConfigAndResults'  # Directory to save results
TRAIN_SCRIPT = 'train.py'  # Path to the training script
DOGRIDSEARCH = False  # If True, perform hyperparameter search for learning rate and weight decay
DOLOSSSEARCH = False  # If True, perform hyperparameter search for loss function settings
DOLAYERSEARCH = False  # If True, perform hyperparameter search for model layer settings
DOHEADSEARCH = False  # If True, perform hyperparameter search for attention head settings
DOVAESEARCH = True  # If True, perform hyperparameter search for VAE latent dimension settings
SEARCH_SPACE = {
    "learning_rate" : [0.001, 0.0005, 0.0001],
    "weight_decay" : [0.0, 0.0001, 0.001]
}
NEXPERIMENTS = 10 # Number of experiments to run for each hyperparameter setting
CONFIG_PATH = './Exp1_ConfigAndResults/exp1.1.loss.yaml'

#
NEXPERIMENTS = 1 if ISDEBUG else NEXPERIMENTS


# Logging
DIR = pathlib.Path(__file__).parent.resolve()
os.makedirs(OUT_DIR, exist_ok=True)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging_level = logging.DEBUG if ISDEBUG else logging.INFO
logging.basicConfig(level=logging_level, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
file_handler = logging.FileHandler(f"{OUT_DIR}/experiment1.1_{time.strftime('%Y%m%d_%H%M%S')}.log")
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s"
)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Load base config
def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_config(cfg, path):
    with open(path, 'w') as f:
        yaml.dump(cfg, f)

### Paratameter Sampling
def grid_params():
    keys = list(SEARCH_SPACE.keys())
    values = list(SEARCH_SPACE.values())
    all_params = []
    for combination in itertools.product(*values):
        params = dict(zip(keys, combination))
        all_params.append(params)
    return all_params

### Setting up and running experiments
def run_train(config_path):
    logger.info(f'Starting training run with config {config_path}')
    result = subprocess.run(['python', TRAIN_SCRIPT, '--config', config_path], capture_output=True, text=True)
    logger.info(f'Training return code: {result.returncode}')
    if result.returncode != 0:
        logger.warning('Training process exited with non-zero status')
    logging.debug(f'Train stdout: {result.stdout}')
    logging.debug(f'Train stderr: {result.stderr}')
    return result.stdout, result.stderr

def parse_val_auc(log_text):
    # Looks for the last 'Best model found at epoch ... AUC: ...' line
    logger.debug("Parsing validation metrics from training log.")
    # logger.debug(f'Log text:\n{log_text}')
    lines = log_text.split('\n')
    # logger.debug(f"Lines to parse: {lines}")
    res = None
    for line in reversed(lines):
        #INFO:__main__:Best model found at epoch 0, Val Loss: 1.39, AUC: 79.20%, AP: 8.26%, P@300: 4.33%, R@300: 0.05%'
        if "Best model metrics saved to" in line:
            filePath = line.split("Best model metrics saved to")[-1].strip()
            logger.debug(f"Found metrics file path: {filePath}")

            # file format:
            # Epoch: 0
            # Val Loss: 1.3394
            # AUC: 0.7706
            # Average Precision: 0.0737
            # Precision@300: 0.0467
            # Recall@300: 0.0005

            res = {}
            with open(filePath, 'r') as f:
                for metricLine in f:
                    if ':' in metricLine:
                        key, value = metricLine.split(':', 1)
                        res[key.strip()] = value.strip()
            if res:
                os.remove(filePath)  # Clean up metrics file after reading
            else:
                logger.warning(f"Metrics file {filePath} was empty or improperly formatted.")
            break
    if res is None:
        logger.warning('No metrics found in training output; check training logs for issues')
    else:
        logger.debug(f'Parsed metrics: {res}')
    return res


def hyperparameter_search(base_cfg):
    results = []  # (index, params, auc)
    logger.info(f'Starting hyperparameter search')
    all_params = grid_params()
    logger.info(f'Grid size: {len(all_params)} combinations')
    for i, params in enumerate(all_params):
        if ISDEBUG and i >= 2:
            logger.info("Debug mode active - limiting hyperparameter search to first 2 combinations.")
            break
        run_start = time.time()
        cfg = copy.deepcopy(base_cfg)
        cfg.update(params)
        temp_cfg_path = f'1.1_temp_config{i}_{time.strftime("%Y%m%d_%H%M%S")}.yaml'
        save_config(cfg, temp_cfg_path)
        logger.info(f'Running hyperparameter search {i+1}/{len(all_params)} with params: {params}')
        out, err = run_train(temp_cfg_path)
        metrics = parse_val_auc(err)
        if metrics is None:
            logger.warning(f'No metrics parsed for params {params}; skipping result aggregation')
        else:
            results.append((i, params, metrics['auc'], metrics))
            duration = time.time() - run_start
            msg =f'Hyperparameter search run {i+1}/{len(all_params)} completed.'
            msg = msg + f' Val LOSS: {metrics["loss"]}, AUC: {metrics["auc"]}, AP: {metrics["average_precision"]}'
            for ki in cfg.get('retrieval_k', [100, 1000, 10000, 100000]):
                msg = msg + f', P@{ki}: {metrics[f"precision_at_{ki}"]}, R@{ki}: {metrics[f"recall_at_{ki}"]}'            
            msg = msg + f' (Duration: {duration:.2f} seconds)'
            logger.info(msg)
        os.remove(temp_cfg_path)

    if not results:
        logger.info("No valid results found. Retry.")
        return None
    
    best = max(results, key=lambda x: x[2] if x[2] is not None else -1)
    msg = f'Hyperparameter search completed. Best params: {best[1]} with AUC: {best[2]}'
    msg = msg + f', Val LOSS: {best[3]["loss"]}, AP: {best[3]["average_precision"]}'
    for ki in base_cfg.get('retrieval_k', [100, 1000, 10000, 100000]):
        msg = msg + f', P@{ki}: {best[3][f"precision_at_{ki}"]}, R@{ki}: {best[3][f"recall_at_{ki}"]}'
    logger.info(msg)
    return best[1]

def run_experiment(base_cfg, param_name, param_value, exp_index):
    """Run a single experiment with given parameters."""
    cfg = copy.deepcopy(base_cfg)
    cfg[param_name] = param_value
    temp_cfg_path = f'temp_config_{param_name}_{param_value}_{exp_index}.yaml'
    save_config(cfg, temp_cfg_path)
    
    logger.info(f'Running experiment: {param_name}={param_value}, iteration {exp_index+1}/{NEXPERIMENTS}')
    out, err = run_train(temp_cfg_path)
    metrics = parse_val_auc(err)
    os.remove(temp_cfg_path)
    return metrics

def experiment_search(search_configs):
    """
    Generic experiment search function.
    search_configs: list of dicts with keys 'name', 'values', and optional 'setup_fn'
    """
    base_cfg = load_config(CONFIG_PATH)
    if ISDEBUG:
        base_cfg['epochs'] = 1

    results = []
    
    for config in search_configs:
        param_name = config['name']
        param_values = config['values']
        setup_fn = config.get('setup_fn', None)
        
        
        for param_value in param_values:
            logger.info(f'Starting experiments for {param_name} with value: {param_value}')
            param_results = []
            cfg = copy.deepcopy(base_cfg)
            cfg.update({param_name: param_value})
            if setup_fn:
                setup_fn(cfg, param_value)

            if DOGRIDSEARCH:
                best = hyperparameter_search(cfg)
                if best:
                    for key, value in best.items():
                        cfg[key] = value
                    logger.info(f'Applied best hyperparameters: {best}')
            
            for i in range(NEXPERIMENTS):
                metrics = run_experiment(cfg, param_name, param_value, i)
                if metrics:
                    logger.info(f'Experiment {i+1} for {param_name}={param_value} metrics: {metrics}')
                    param_results.append(metrics)
                else:
                    logger.warning(f'Experiment {i+1} for {param_name}={param_value} produced no metrics')
            
            results.append((param_name, param_value, param_results))
            logger.info(f'Completed experiments for {param_name}={param_value}\n')        
        logger.info(f'Completed all experiments for parameter: {param_name}\n')
    return aggregate_results(results)

def aggregate_results(results):
    """Aggregate and save experiment results."""
    pdList = []
    for param_name, param_value, metrics_list in results:
        col_name = f'{param_name}={param_value}'
        df_data = []
        for metrics in metrics_list:
            for metric, value in metrics.items():
                df_data.append({'metric': metric, 'value': value})
        
        resultDf = pd.DataFrame(df_data)
        # Ensure only numeric values are aggregated
        resultDf['value'] = pd.to_numeric(resultDf['value'], errors='coerce')
        numeric_df = resultDf.dropna(subset=['value'])

        mean_df = numeric_df.groupby('metric')['value'].mean().rename(f'{col_name}_mean')
        std_df = numeric_df.groupby('metric')['value'].std().rename(f'{col_name}_std')
        pdList.append(mean_df)
        pdList.append(std_df)
    
    finalDf = pd.concat(pdList, axis=1, join='outer')
    logger.info(f'Final aggregated results:\n{finalDf}')
    result_path = os.path.join(OUT_DIR, f'experiment_results_{time.strftime("%Y%m%d_%H%M%S")}.csv')
    finalDf.to_csv(result_path)
    logger.info(f'Saved results to {result_path}')
    return finalDf

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    
    search_configs = []
    
    if DOLOSSSEARCH:
        logger.info("Loss function experiments: YES")
        search_configs.append({
            'name': 'recon_loss',
            'values': ['bpr', 'binary'],
            'setup_fn': lambda cfg, val: cfg.update({'negative_sampling_method': 'batch_random' if val == 'binary' else 'pairwise_random'})
        })
    
    if DOLAYERSEARCH:
        logger.info("Layer architecture experiments: YES")
        search_configs.append({
            'name': 'encoder',
            'values': ['sage_encoder', 'gat_encoder'],
            'setup_fn': lambda cfg, val: cfg.update({
                'learning_rate': 0.0005 if val == 'gat_encoder' else 0.0001,
                'weight_decay': 0 if val == 'sage_encoder' else 0.0001
            })
        })

    if DOHEADSEARCH:
        logger.info("Attention head experiments: YES")
        search_configs.append({
            'name': 'heads',
            'values': [1, 2, 4, 8],
            'setup_fn': lambda cfg, val: cfg.update({'encoder': 'gat_encoder'})
        })
    
    if DOVAESEARCH:
        logger.info("GAE vs VGAE experiments: YES")
        search_configs.append({
            'name': 'variational',
            'values': [False, True]
        })
    
    experiment_search(search_configs)
    logger.info("DONE.")
