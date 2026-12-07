import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "runtime" / "utils"
sys.path.insert(0, str(LIB))

from config_loader import (  # noqa: E402
    ConfigError, deep_merge, load_config_chain, merge_configs, read_config,
)


class ConfigLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.root / name
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def test_read_config_rejects_duplicate_keys(self):
        path = self.write("dup.yaml", "a: 1\na: 2\n")
        with self.assertRaisesRegex(ConfigError, "duplicate_config_key"):
            read_config(path)

    def test_read_config_rejects_non_mapping_root(self):
        path = self.write("list.yaml", "- a\n- b\n")
        with self.assertRaisesRegex(ConfigError, "config_root_must_be_mapping"):
            read_config(path)

    def test_deep_merge_maps_and_replaces_lists(self):
        base = {"run": {"tools": ["gsplat"], "name": "a"}}
        override = {"run": {"tools": ["sensorsim"]}}
        merged = deep_merge(base, override)
        self.assertEqual(merged["run"], {"tools": ["sensorsim"], "name": "a"})
        self.assertEqual(base["run"]["tools"], ["gsplat"])

    def test_merge_configs_applies_overlays_in_order(self):
        merged = merge_configs({"a": 1, "b": 1}, [{"b": 2}, {"b": 3}])
        self.assertEqual(merged, {"a": 1, "b": 3})

    def test_extends_chain_merges_parent_and_child(self):
        self.write("base.yaml", textwrap.dedent("""
            profile: zero-foundry-collection
            dataset:
              name: InteriorGS
              target_type: object
        """))
        child = self.write("child.yaml", textwrap.dedent("""
            extends: base.yaml
            dataset:
              target_type: point
        """))
        merged, sources, identity = load_config_chain(child)
        self.assertEqual(merged["dataset"]["name"], "InteriorGS")
        self.assertEqual(merged["dataset"]["target_type"], "point")
        self.assertEqual(sources, [str(self.root / "base.yaml"), str(child)])
        self.assertEqual(identity["profile"], "zero-foundry-collection")
        self.assertNotIn("extends", merged)

    def test_extends_cycle_rejected(self):
        self.write("a.yaml", "extends: b.yaml\n")
        self.write("b.yaml", "extends: a.yaml\n")
        with self.assertRaisesRegex(ConfigError, "config_extends_cycle"):
            load_config_chain(self.root / "a.yaml")

    def test_identity_mutation_rejected(self):
        self.write("base.yaml", textwrap.dedent("""
            profile: zero-foundry-collection
            dataset: {name: InteriorGS, target_type: object}
        """))
        child = self.write("child.yaml", textwrap.dedent("""
            extends: base.yaml
            profile: other-profile
        """))
        with self.assertRaisesRegex(ConfigError, "overlay_identity_mutation"):
            load_config_chain(child)


if __name__ == "__main__":
    unittest.main()
