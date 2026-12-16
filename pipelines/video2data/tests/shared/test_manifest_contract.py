"""Manifest validation resolves schemas from the packaged shared/schemas directory."""
import jsonschema
import pytest

from video2data.shared.contracts.manifest import validate_manifest


def test_asset_manifest_validation_uses_packaged_schema():
    with pytest.raises(jsonschema.ValidationError):
        validate_manifest("asset", {})


def test_generation_manifest_contract_is_removed_with_the_generation_branch():
    with pytest.raises(ValueError, match="unknown_manifest_contract"):
        validate_manifest("generation", {})
