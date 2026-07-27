from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECSYS_", env_file=".env", extra="ignore")

    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")

    sample_fraction: float = 1.0
    random_seed: int = 42

    mf_n_factors: int = 50
    mf_n_epochs: int = 20
    mf_learning_rate: float = 0.005
    mf_regularization: float = 0.02

    cache_ttl_seconds: int = 300


settings = Settings()
