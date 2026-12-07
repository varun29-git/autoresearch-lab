"""Official BFCL AST scoring with a minimal local import shim.

The checker is vendored from the official Gorilla repository at
``bfcl_eval/eval_checker/ast_eval/ast_checker.py`` (SHA256
2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538).
Only unrelated cloud-model imports are replaced locally; the AST logic is
unchanged.
"""
from __future__ import annotations

import enum
import sys
import types
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor" / "bfcl_ast_checker.py"


def _load():
    if "bfcl_eval.constants.enums" not in sys.modules:
        enums = types.ModuleType("bfcl_eval.constants.enums")

        class Language(enum.Enum):
            PYTHON = "python"
            JAVA = "java"
            JAVASCRIPT = "javascript"

        enums.Language = Language
        sys.modules["bfcl_eval.constants.enums"] = enums
    if "bfcl_eval.constants.model_config" not in sys.modules:
        cfg = types.ModuleType("bfcl_eval.constants.model_config")

        class Entry:
            underscore_to_dot = False

        cfg.MODEL_CONFIG_MAPPING = {"spark-native": Entry()}
        sys.modules["bfcl_eval.constants.model_config"] = cfg
    if "bfcl_eval.constants.type_mappings" not in sys.modules:
        types_mod = types.ModuleType("bfcl_eval.constants.type_mappings")
        types_mod.JAVA_TYPE_CONVERSION = {}
        types_mod.JS_TYPE_CONVERSION = {}
        sys.modules["bfcl_eval.constants.type_mappings"] = types_mod
    if "bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter" not in sys.modules:
        java = types.ModuleType("bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter")
        java.java_type_converter = lambda value, *args: value
        sys.modules[java.__name__] = java
    if "bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter" not in sys.modules:
        js = types.ModuleType("bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter")
        js.js_type_converter = lambda value, *args: value
        sys.modules[js.__name__] = js

    namespace = {}
    exec(compile(VENDOR.read_text(), str(VENDOR), "exec"), namespace)
    return namespace


def checker():
    ns = _load()
    return ns["ast_checker"], ns["Language"]


def score(category: str, functions: list[dict], model_output: list[dict],
          possible_answers: list[dict]) -> dict:
    ast_checker, language = checker()
    return ast_checker(functions, model_output, possible_answers,
                       language.PYTHON, category, "spark-native")
