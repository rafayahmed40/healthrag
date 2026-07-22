from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Postgres
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "healthrag"
    postgres_user: str = "healthrag"
    postgres_password: str = "healthrag"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_raw: str = "pubmed-raw"

    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_doc_changed: str = "doc.changed"
    kafka_topic_chunk_embed_needed: str = "chunk.embed_needed"
    kafka_topic_chunk_delete_needed: str = "chunk.delete_needed"

    # Embed service
    embed_service_url: str = "http://localhost:8001"
    embed_batch_size: int = 32
    embed_model: str = "all-MiniLM-L6-v2"

    # NCBI
    ncbi_email: str = "user@example.com"
    ncbi_api_key: str = ""

    # Qdrant collection names
    qdrant_base_collection: str = "pubmed_base_v1"
    qdrant_delta_collection: str = "pubmed_delta"
    qdrant_vector_dim: int = 384

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
