import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    LLM_MODE = os.getenv("LLM_MODE", "ollama")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    SERVICE_PORT = int(os.getenv("SERVICE_PORT", "8002"))

    # Providers
    TRANSLATION_PROVIDER = os.getenv("TRANSLATION_PROVIDER", "llm")  # llm|google|azure (llm default)
    TTS_PROVIDER = os.getenv("TTS_PROVIDER", "gtts")  # gtts|azure|polly|google

    # Geocoding / resources (defaults to open data)
    OSM_NOMINATIM_URL = os.getenv("OSM_NOMINATIM_URL", "https://nominatim.openstreetmap.org")
    OVERPASS_URL = os.getenv("OVERPASS_URL", "https://overpass-api.de/api/interpreter")
    RESOURCE_SEARCH_RADIUS_METERS = int(os.getenv("RESOURCE_SEARCH_RADIUS_METERS", "8000"))
    RESOURCE_LIMIT = int(os.getenv("RESOURCE_LIMIT", "5"))
    DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "India")
    HTTP_USER_AGENT = os.getenv("HTTP_USER_AGENT", "Legal-Assistant/1.0 (+https://example.org)")

settings = Settings()