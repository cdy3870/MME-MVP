"""MOD-139: the open-weight models we can size and tune for self-hosting.

`catalog/self_hosted_models.yaml` lists them with what static sizing needs (sizing.py's
`ModelFacts`): the parameter count, which config.json doesn't give, and the config.json fields,
so sizing needs no download. It sits next to catalog.yaml, which lists API offerings only.

A model is found by its Hugging Face id or any of its `also_called` names, compared on the last
path part and case-insensitively, so a migration-eval candidate such as
`together/Qwen/Qwen3-8B` finds `Qwen/Qwen3-8B`.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from migration_eval.capture.file_checks import FileRejected
from migration_eval.gpu.sizing import ModelFacts

FILENAME = "self_hosted_models.yaml"  # next to the catalog


class OpenModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    parameters_b: float = Field(gt=0)
    bytes_per_parameter: float = Field(gt=0)
    num_hidden_layers: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    max_position_embeddings: int = Field(gt=0)
    also_called: list[str] = []
    as_of: date
    source_url: str

    def facts(self) -> ModelFacts:
        return ModelFacts.from_hf_config(
            self.model,
            {
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "max_position_embeddings": self.max_position_embeddings,
            },
            self.parameters_b,
            self.bytes_per_parameter,
        )

    def names(self) -> set[str]:
        return {_key(self.model), *(_key(n) for n in self.also_called)}

    @property
    def max_context(self) -> int:  # the same name as the model repository's offered models (MR-8)
        return self.max_position_embeddings


class OpenModels(BaseModel):
    models: list[OpenModel]

    def find(self, name: str) -> OpenModel | None:
        """The model `name` refers to (its id, or a provider's name for it), or None."""
        key = _key(name)
        return next((m for m in self.models if key in m.names()), None)


def _key(name: str) -> str:
    return name.rsplit("/", 1)[-1].lower()


def load_open_models(path: Path) -> OpenModels:
    """Read and validate the file. Raise FileRejected on a missing file or a bad entry."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return OpenModels.model_validate(data)
    except OSError as e:
        raise FileRejected(f"{path}: cannot be read ({e.strerror}).") from None
    except (yaml.YAMLError, ValidationError) as e:
        raise FileRejected(f"{path}: not a valid list of self-hosted models: {e}") from None
