"""Current RegVAR input schema."""
import hashlib
import json
from pathlib import Path

CONTRACT = json.loads(Path(__file__).with_name('feature_contract.json').read_text())


def validate_columns(modality, columns):
    columns = list(map(str, columns))
    expected = CONTRACT['modalities'][modality]
    actual = hashlib.sha256('\n'.join(columns).encode('utf-8')).hexdigest()
    if len(columns) != expected['count'] or actual != expected['columns_sha256']:
        raise ValueError(f'{modality}: feature names/order do not match the fixed {expected["count"]}-column contract')


def validate_manifest(manifest):
    if manifest.get('feature_release_id') != CONTRACT['feature_release_id']:
        raise ValueError('Only the fixed RegVAR feature release is supported')
    for modality, spec in CONTRACT['modalities'].items():
        if manifest.get('feature_counts', {}).get(modality) != spec['count']:
            raise ValueError(f'{modality}: manifest count differs from the fixed feature contract')
