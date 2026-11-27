"""Shared file contracts; legacy ROS and current video formats are explicit alternatives."""
from pathlib import Path
import jsonschema
from common.storage.local import read_json

def validate_manifest(name, payload):
    if name not in {'asset','episode','segment','dataset','generation'}:
        raise ValueError('unknown_manifest_contract')
    schema=Path(__file__).resolve().parents[2]/'drone_pipeline/schemas'/(name+'_manifest.schema.json')
    jsonschema.Draft202012Validator(read_json(schema)).validate(payload)
    return payload
