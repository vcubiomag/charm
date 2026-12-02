import configparser
import json

from charm.logging import logger


def read_ini(config_file):
    """Read an .ini file and return its content as a nested dictionary.

    Values are parsed as JSON, so the type follows the literal:
        int = 1
        float = 1.2
        bool = true/false (lower case)
        str = "string" (double quotes)
        list = [1, 2, 3]
        dict = {"a": 1, "b": 2} (keys must be strings)

    Parameters
    -------------
    config_file: str
        Name of configuration file

    Returns
    ---------
    config: dict
        Nested dictionary with parsed values for each section
    """
    logger.info(f"Reading settings from {config_file}")
    cfg = configparser.ConfigParser()
    if not cfg.read(config_file):
        raise OSError(f"Could not read the settings file {config_file}")

    config = {}
    for section in cfg.sections():
        config[section] = {}
        for key, value in cfg[section].items():
            try:
                config[section][key] = json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"Could not parse {section}.{key} = {value} in {config_file}") from e

    return config
