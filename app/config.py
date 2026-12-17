import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict
load_dotenv()



class Settings(BaseSettings):
    # NVIDIA - Chat and Vision
    nvidia_api_key: str = ''
    nvidia_base_url: str = 'https://integrate.api.nvidia.com/v1'
    nvidia_chat_model: str = 'nvidia/nemotron-3.5-lightning-30b-a3b'
    nvidia_vision_model: str = 'nvidia/nemotron-3.5-super-vl-120b-a12b'

    # OpenAI - Embeddings and Audio
    openai_api_key: str = ''
    openai_embed_model: str = 'text-embedding-3-small'
    openai_whisper_model: str = 'whisper-1'
    openai_tts_model: str = 'tts-1'

    # Pinecone - Vector Database
    pinecone_api_key: str = ''
    pinecone_index: str = 'medical-agent-demo'

    # Tavily - Web Search
    tavily_api_key: str = ''

    # Application
    api_token: str = ''
    allowed_origins: str = 'http://localhost:8000,http://127.0.0.1:8000'

    model_config = SettingsConfigDict(
        env_file='.env',
        extra='ignore'
    )

settings = Settings()

