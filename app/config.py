from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Ayenix Live Translator"
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    cors_origins: str = Field("http://localhost:5173", alias="CORS_ORIGINS")
    stt_model: str = Field("gpt-4o-mini-transcribe", alias="STT_MODEL")
    translation_model: str = Field("gpt-4o-mini", alias="TRANSLATION_MODEL")
    input_sample_rate: int = Field(24000, alias="INPUT_SAMPLE_RATE")
    processing_chunk_ms: int = Field(2500, alias="PROCESSING_CHUNK_MS")
    max_buffer_seconds: int = Field(8, alias="MAX_BUFFER_SECONDS")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
