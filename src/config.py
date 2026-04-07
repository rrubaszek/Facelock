from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    model_dir: Path = Path(__file__).parent / "models" / "weights"
    images_dir: Path = Path(__file__).parent / "images"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    collection_name: str = "faces"
    similarity_threshold: float = 0.6
    device: str = "cpu"
    device_mtcnn: str = "CPU:0"
    logging_level: int = 20  # INFO

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()