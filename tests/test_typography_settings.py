import json
import tempfile
import unittest
from types import SimpleNamespace

from babeldoc.format.pdf.high_level import _rust_stage_configs
from babeldoc.format.pdf.translation_config import TranslationConfig


class TypographySettingsTest(unittest.TestCase):
    def config(self, directory, **kwargs):
        return TranslationConfig(
            None, "sample.pdf", "en", "zh-CN", object(), working_dir=directory,
            output_dir=directory, **kwargs,
        )

    def test_role_settings_reach_typesetter_and_defaults_stay_optional(self):
        styles = {"caption": {"scale": 1.15, "family": "serif", "latin_family": "auto"}}
        context = SimpleNamespace(font_source_styles={})
        with tempfile.TemporaryDirectory() as directory:
            default = self.config(directory)
            self.assertNotIn("typography", _rust_stage_configs(default, context)["typesetting"]["config_fields"])
            configured = self.config(directory, typography=json.dumps(styles))
            self.assertEqual(
                _rust_stage_configs(configured, context, 7)["typesetting"]["config_fields"]["page_offset"], 7
            )
            self.assertEqual(
                _rust_stage_configs(configured, context)["typesetting"]["config_fields"]["typography"],
                styles,
            )

    def test_rejects_unrecognized_families_and_invalid_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            for setting in ({"header": {}}, {"caption": {"scale": True}},
                            {"title": {"scale": 0}}, {"body": {"scale": float("nan")}},
                            {"caption": {"latin_family": "missing"}}, {"footnote": {"size": 15}}):
                with self.subTest(setting=setting), self.assertRaises(ValueError):
                    self.config(directory, typography=setting)
