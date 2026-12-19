"""Catalog completeness and formatting contracts; no Blender required."""
import importlib.util
import json
from pathlib import Path
import string
import unittest

ROOT = Path(__file__).parents[1] / "pso2_tools"
spec = importlib.util.spec_from_file_location("translation_tests", ROOT / "translations.py")
translations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(translations)


def fields(message):
    return sorted((name, fmt, conversion)
                  for _, name, fmt, conversion in string.Formatter().parse(message)
                  if name is not None)


class TranslationTests(unittest.TestCase):
    def test_all_languages_have_the_same_complete_catalog(self):
        keys = set(translations.catalog("en_US"))
        self.assertGreater(len(keys), 500)
        for locale in translations.LOCALES:
            with self.subTest(locale=locale):
                self.assertEqual(set(translations.catalog(locale)), keys)
                self.assertTrue(all(translations.catalog(locale).values()))

    def test_format_fields_and_numeric_specifiers_survive_translation(self):
        for locale in translations.LOCALES:
            for source, target in translations.catalog(locale).items():
                with self.subTest(locale=locale, source=source):
                    self.assertEqual(fields(source), fields(target))

    def test_english_is_the_source_and_unsupported_languages_fall_back(self):
        english = translations.catalog("en_US")
        self.assertTrue(all(key == value for key, value in english.items()))
        self.assertEqual(translations.catalog("fr_FR"), english)
        self.assertEqual(translations.catalog("en_GB"), english)

    def test_chinese_aliases_and_traditional_catalog(self):
        self.assertEqual(translations.catalog("zh_CN"), translations.catalog("zh_HANS"))
        self.assertEqual(translations.catalog("zh_TW"), translations.catalog("zh_HANT"))
        self.assertNotEqual(translations.catalog("zh_HANS")["Game Skinning"],
                            translations.catalog("zh_HANT")["Game Skinning"])

    def test_technical_names_stay_unchanged(self):
        for locale in translations.LOCALES:
            for name in ("AQN", "NGS", "SA", "T1", "T2", "Blender"):
                self.assertEqual(translations.catalog(locale)[name], name)
        self.assertTrue(all("\u00b7" not in text
                            for text in translations.catalog("ko_KR").values()))

    def test_catalogs_are_plain_utf8_json_without_runtime_dependencies(self):
        for locale in translations.LOCALES:
            data = json.loads((ROOT / "locales" / (locale + ".json")).read_text(encoding="utf8"))
            self.assertEqual(data, translations.catalog(locale))


if __name__ == "__main__":
    unittest.main()
