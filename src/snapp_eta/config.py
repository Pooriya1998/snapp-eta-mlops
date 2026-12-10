"""Read the YAML file that holds every setting of the pipeline."""
from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED_SECTIONS = ("seed", "data", "features", "model", "artifacts")



def load_config(path: str | Path) -> dict:
    """Return the YAML file at ``path`` as a dict.

    Raise ``ValueError`` whose message names every section of
    ``REQUIRED_SECTIONS`` that the file does not have.
    """

    # Step 1: Convert the input path to a Path object
    path = Path(path)

    # Step 2: Open and read the YAML file
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Step 3: Find all missing required sections
    missing_sections = [
        section
        for section in REQUIRED_SECTIONS
        if not isinstance(config, dict) or section not in config
    ]

    # Step 4: Raise an error if any required section is missing
    if missing_sections:
        missing = ", ".join(missing_sections)
        raise ValueError(
            f"Missing required config sections: {missing}"
        )

    # Step 5: Return the configuration without modification
    return config
