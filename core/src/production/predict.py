"""RegVAR production with fixed, sample-wise expert transforms (no cohort ranks).

Classifier probabilities remain in [0, 1]. The anchor is mapped to [0, 1]
using (1 + tanh((direction * value - training_median) / training_IQR)) / 2.
The existing fusion input adapter then maps all five inputs to [-1, 1].
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'

from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from src.production.dyam import ProductionDyAM, predict as fusion_predict
from src.paths import ROOT
EXPERTS = ('evo2_compressed', 'alphagenome_compressed', 'alpha_anchor', 'omics_compressed', 'score_prior')
from src.training.feature_inputs import load_dataset, load_primary_matrix
from src.training.trimodal_architecture import predict_compressed_expert

RELEASE_ID = 'RegVAR'


def anchor_values(frame, feature):
    values = pd.to_numeric(frame[feature.column], errors='coerce').to_numpy(dtype=float)
    return feature.direction * np.where(np.isfinite(values), values, feature.median)


def fit_anchor_transform(expert, training_frame):
    parameters = []
    for feature in expert.selected:
        values = anchor_values(training_frame, feature)
        center = float(np.median(values))
        q25, q75 = np.quantile(values, [.25, .75])
        scale = float(q75 - q25)
        scale_rule = 'IQR'
        if scale <= 0:
            scale = float(np.std(values))
            scale_rule = 'std_fallback'
        if scale <= 0:
            scale = 1.0
            scale_rule = 'constant_fallback'
        parameters.append(dict(column=feature.column, direction=feature.direction,
                               median=feature.median, center=center, scale=scale,
                               scale_rule=scale_rule))
    if not parameters:
        raise ValueError('Empty anchor expert')
    return parameters


def transform_anchor(expert, frame, parameters):
    if len(expert.selected) != len(parameters):
        raise ValueError('Anchor transform count mismatch')
    outputs = []
    for feature, par in zip(expert.selected, parameters):
        if (feature.column, feature.direction, feature.median) != (par['column'], par['direction'], par['median']):
            raise ValueError('Anchor transform does not match fitted expert')
        if not np.isfinite([par['center'], par['scale']]).all() or par['scale'] <= 0:
            raise ValueError('Invalid fixed anchor scale')
        outputs.append((1 + np.tanh((anchor_values(frame, feature) - par['center']) / par['scale'])) / 2)
    return np.mean(outputs, axis=0)


def load_model(path=None, device=None):
    path = ROOT / 'weights/model.joblib' if path is None else path
    bundle = joblib.load(path)
    if bundle.get('release_id') != RELEASE_ID or tuple(bundle['branches']) != EXPERTS:
        raise ValueError('Not a RegVAR production model')
    contract_path = ROOT / 'core/src/production/feature_contract.json'
    if hashlib.sha256(contract_path.read_bytes()).hexdigest() != bundle['feature_contract_sha256']:
        raise ValueError('Feature contract hash mismatch')
    contract = json.loads(contract_path.read_text(encoding='utf-8-sig'))
    branch = bundle['branches']['omics_compressed']
    if branch['columns'] != contract['omics_columns'] or branch['expert']['input_dim'] != 361:
        raise ValueError('Omics contract mismatch')
    score = bundle['branches']['score_prior']
    if score['columns'] != contract['score_columns'] or len(score['columns']) != contract['score_count']:
        raise ValueError('Score contract mismatch')
    if bundle.get('input_transform') != 'fixed_samplewise':
        raise ValueError('Unknown sample-wise transform')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model = ProductionDyAM().to(device)
    model.load_state_dict(bundle['state_dict'], strict=True)
    model.eval()
    return bundle, model, device


def expert_inputs(bundle, features, matrices):
    """Pure row-wise inference; matrices must already obey the feature contract."""
    values = {}
    with threadpool_limits(limits=4):
        for name, branch in bundle['branches'].items():
            if branch['kind'] == 'alpha':
                values[name] = transform_anchor(branch['expert'], features, bundle['anchor_transform'])
            elif branch['kind'] == 'ridge':
                values[name] = branch['expert'].predict_proba(features.loc[:, branch['columns']])[:, 1]
            else:
                values[name] = predict_compressed_expert(branch['expert'], matrices[branch['modality']])
    result = pd.DataFrame(values)
    array = result.loc[:, list(EXPERTS)].to_numpy()
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError('Nonfinite or out-of-range expert input')
    return result


def load_inputs(bundle, feature_root, tag):
    expected_release = bundle.get('evo2_feature_release')
    if expected_release is not None:
        manifest = json.loads((Path(feature_root)/'manifest.json').read_text(encoding='utf-8-sig'))
        if manifest.get('evo2_feature_release') != expected_release:
            raise ValueError('Evo2 feature release does not match the fitted model')
    dataset = load_dataset(Path(feature_root), tag)
    matrices = {}
    for branch in bundle['branches'].values():
        if branch['kind'] == 'pca':
            matrices[branch['modality']], _ = load_primary_matrix(
                Path(feature_root), dataset, branch['modality'], branch['columns'])
    return dataset, matrices


def predict_dataset(bundle, model, device, feature_root, tag):
    dataset, matrices = load_inputs(bundle, feature_root, tag)
    values = expert_inputs(bundle, dataset.features, matrices)
    result = dataset.samples.copy()
    result['RegVAR'] = predict_inputs(model, values, device)
    return result


def predict_inputs(model, values, device):
    missing = set(EXPERTS)-set(values.columns)
    if missing or not len(values):
        raise ValueError(f'Missing experts or empty input: {sorted(missing)}')
    array = values.loc[:, list(EXPERTS)].to_numpy()
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError('Expert inputs must be finite and in [0, 1]')
    return fusion_predict(model, values, device)
