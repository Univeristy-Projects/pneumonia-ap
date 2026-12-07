"""Read the project YAML config and use a section as argparse defaults.

Each script calls ``use_config_defaults(parser, path, "train")`` before the real
``parse_args()``. A key such as ``lr`` in the ``train`` section then becomes the
default for ``--lr``. Explicit CLI flags still win because they are parsed after
the defaults are installed.
"""
from pathlib import Path

import yaml


def load_config(path):
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError(f"config root must be a mapping: {config_path}")
    return config


def use_config_defaults(parser, path, section):
    if not path:
        return
    values = load_config(path).get(section, {})
    if not isinstance(values, dict):
        raise ValueError(f"config section '{section}' must be a mapping")

    accepted = {action.dest for action in parser._actions}
    unknown = sorted(set(values) - accepted)
    if unknown:
        print(f"[config] {section}: ignoring keys not used by this script: {', '.join(unknown)}")
    parser.set_defaults(**{key: value for key, value in values.items() if key in accepted})
