"""Shared file contracts; legacy ROS and current video formats are explicit alternatives."""
from pathlib import Path
import jsonschema
from video2data.shared.storage.local import read_json

def validate_manifest(name, payload):
    if name not in {'asset','episode','segment','dataset'}:
        raise ValueError('unknown_manifest_contract')
    schema=Path(__file__).resolve().parents[1]/'schemas'/(name+'_manifest.schema.json')
    jsonschema.Draft202012Validator(read_json(schema)).validate(payload)
    return payload
