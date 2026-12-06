"""Find the saved selector profile and the registry entry of a model.

The profile format and ``load_profile`` / ``confidence`` come from
``selector.profile``; the registry is ``configs/registry/models.yaml``
(``common.models``). This module only decides which entry to read.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from common.models import load_models
from selector.profile import PROFILES_ROOT, Profile, load_profile

if TYPE_CHECKING:
    from common.models import ModelSpec


def profiles_dir() -> Path:
    """Return the folder with the profile files.

    Returns:
        ``$PROFILES_DIR`` if set, otherwise ``selector.profile.PROFILES_ROOT``.
    """
    return Path(os.environ.get("PROFILES_DIR", PROFILES_ROOT))


def find_profile(model: str) -> Profile | None:
    """Find the profile of a model by short name or Hugging Face id.

    Args:
        model: Short name (``"qwen1.5b"``, the file name in ``profiles/``) or
            Hugging Face id (``"Qwen/Qwen2.5-1.5B-Instruct"``).

    Returns:
        The profile, or None if no profile matches.

    Raises:
        ValueError: If the profile file that matches by name is invalid.
    """
    directory = profiles_dir()
    if Path(model).name == model:  # plain name, no path parts
        direct = directory / f"{model}.json"
        if direct.is_file():
            return load_profile(direct)
    for path in sorted(directory.glob("*.json")):
        try:
            profile = load_profile(path)
        except (ValueError, json.JSONDecodeError):
            continue  # an invalid file must not hide the valid ones
        if profile.model_id == model:
            return profile
    return None


def list_profiles() -> list[Profile]:
    """Load every valid profile in the profile folder (invalid files are skipped).

    Returns:
        The profiles, sorted by file name.
    """
    profiles = []
    for path in sorted(profiles_dir().glob("*.json")):
        try:
            profiles.append(load_profile(path))
        except (ValueError, json.JSONDecodeError):
            continue
    return profiles


def registry_entry(model: str) -> ModelSpec | None:
    """The model's entry in ``configs/registry/models.yaml``, by short name or Hugging Face id.

    Args:
        model: Short name (``qwen3-1.7b``) or Hugging Face id (``Qwen/Qwen3-1.7B``).

    Returns:
        The entry, or ``None`` if the model is not registered.
    """
    models = load_models()
    if model in models:
        return models[model]
    return next((spec for spec in models.values() if spec.hf_id == model), None)
