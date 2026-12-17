
import base64
import binascii
import io
import secrets
from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from app.config import settings
from app.agent import graph


# ============================================================
# APPLICATION PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MAX_IMAGE_BYTES = 5_000_000
MAX_IMAGE_BASE64_LENGTH = 7_000_000
MAX_AUDIO_BYTES = 10_000_000


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="Chandu MediGuide Agent",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.allowed_origins.split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Conversation-ID"
    ],
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ChatRequest(BaseModel):

    message: str = Field(
        default="",
        max_length=4000
    )

    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )

    image_data: str | None = Field(
        default=None,
        max_length=MAX_IMAGE_BASE64_LENGTH
    )

    @model_validator(mode="after")
    def validate_message_or_image(self):

        if not self.message.strip() and not self.image_data:
            raise ValueError(
                "Provide a message or attach an image."
            )

        return self


class SpeakRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=3000
    )


# ============================================================
# AUTHENTICATION
# ============================================================

def auth(authorization: str | None):

    if settings.api_token and not secrets.compare_digest(
        authorization or "",
        f"Bearer {settings.api_token}"
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_image_signature(raw: bytes, mime: str):

    if mime == "image/jpeg":

        valid = raw.startswith(b"\xff\xd8\xff")

    elif mime == "image/png":

        valid = raw.startswith(
            b"\x89PNG\r\n\x1a\n"
        )

    elif mime == "image/webp":

        valid = (
            len(raw) >= 12
            and raw.startswith(b"RIFF")
            and raw[8:12] == b"WEBP"
        )

    else:

        valid = False

    if not valid:

        raise HTTPException(
            status_code=400,
            detail="Image content does not match its declared format."
        )


def decode_image_data(data: str):

    if not data.startswith("data:"):

        raise HTTPException(
            status_code=400,
            detail="Expected a Base64 image data URL."
        )

    try:

        header, payload = data.split(",", 1)

        if not header.endswith(";base64"):

            raise ValueError(
                "Image must use Base64 encoding."
            )

        mime = header[5:].split(";")[0].lower()

        allowed_mimes = {
            "image/jpeg",
            "image/png",
            "image/webp"
        }

        if mime not in allowed_mimes:

            raise ValueError(
                "Only JPEG, PNG, and WebP images are supported."
            )

        raw = base64.b64decode(
            payload,
            validate=True
        )

        if not raw:

            raise ValueError(
                "Image is empty."
            )

        if len(raw) > MAX_IMAGE_BYTES:

            raise ValueError(
                "Image exceeds the 5 MB limit."
            )

        validate_image_signature(raw, mime)

        return raw, mime

    except (ValueError, IndexError, binascii.Error) as exc:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}"
        ) from exc


# ============================================================
# NVIDIA VISION
# ============================================================

def inspect_image(data: str | None):

    if not data:
        return ""

    if not settings.nvidia_api_key:

        raise HTTPException(
            status_code=503,
            detail="NVIDIA API key is not configured."
        )

    # Validate Base64 and actual image format before sending.
    raw, mime = decode_image_data(data)

    # Reconstruct a clean data URL from validated bytes.
    validated_data_url = (
        f"data:{mime};base64,"
        + base64.b64encode(raw).decode("ascii")
    )

    client = OpenAI(
        api_key=settings.nvidia_api_key,
        base_url=settings.nvidia_base_url,
        timeout=60
    )

    try:

        result = client.chat.completions.create(

            model=settings.nvidia_vision_model,

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a medical image observation assistant. "
                        "Describe only objectively visible features. "
                        "Do not diagnose diseases, estimate severity, "
                        "or claim that a condition is absent. "
                        "Do not infer patient identity or medical history. "
                        "Clearly state when an image is unclear or "
                        "insufficient for reliable observation. "
                        "Keep the description concise and factual."
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe the visible medical-relevant "
                                "features in this image."
                            )
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": validated_data_url
                            }
                        }
                    ]
                }
            ],

            max_tokens=300
        )

        observation = (
            result.choices[0].message.content or ""
        )

        if not observation.strip():

            raise RuntimeError(
                "NVIDIA vision returned an empty response."
            )

        return observation.strip()

    except Exception as exc:

        print(
            "NVIDIA vision error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Medical image analysis is temporarily unavailable."
        ) from exc


# ============================================================
# HOME
# ============================================================

@app.get("/", response_class=HTMLResponse)
def home():

    return (
        ROOT / "templates" / "index.html"
    ).read_text(encoding="utf-8")


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    configured = bool(
        settings.nvidia_api_key
        and settings.openai_api_key
        and settings.pinecone_api_key
    )

    return {
        "status": "ok",
        "configured": configured,
        "nvidia": bool(settings.nvidia_api_key),
        "openai": bool(settings.openai_api_key),
        "pinecone": bool(settings.pinecone_api_key),
        "tavily": bool(settings.tavily_api_key),
        "chat_ready": configured
    }


# ============================================================
# CHAT ENDPOINT
# ============================================================

@app.post("/api/chat")
def chat(

    payload: ChatRequest,

    authorization: str | None = Header(
        default=None
    ),

    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):

    auth(authorization)

    if not all([
        settings.nvidia_api_key,
        settings.openai_api_key,
        settings.pinecone_api_key
    ]):

        raise HTTPException(
            status_code=503,
            detail=(
                "Configure NVIDIA, OpenAI, and Pinecone "
                "API keys in .env"
            )
        )

    # --------------------------------------------------------
    # CLEAN CONVERSATION HISTORY
    # --------------------------------------------------------

    history = [

        {
            "role": item["role"],
            "content": item["content"]
        }

        for item in payload.history

        if (
            item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        )

    ][:10]

    # --------------------------------------------------------
    # CONVERSATION THREAD
    # --------------------------------------------------------

    thread_id = conversation_id or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # ----------------------------------------------------
        # IMAGE UNDERSTANDING
        # ----------------------------------------------------

        observation = inspect_image(
            payload.image_data
        )

        # ----------------------------------------------------
        # LANGGRAPH EXECUTION
        # ----------------------------------------------------

        question = payload.message.strip()

        if not question and observation:

            question = (
                "Please explain the visible features in "
                "the attached image. Provide educational "
                "information and explain any limitations."
            )

        state = graph.invoke(

            {
                "question": question,

                "history": history,

                "image_description": observation,

                "kb": [],

                "web": [],

                "answer": "",

                "route": ""
            },

            config=config
        )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        kb_sources = [

            {
                "type": "pdf",
                "page": item.get("page"),
                "score": item.get("score")
            }

            for item in state.get("kb", [])

        ]

        web_sources = [

            {
                "type": "web",
                "url": item.get("url"),
                "title": item.get("title")
            }

            for item in state.get("web", [])

        ]

        tools_used = ["pinecone"]

        if (
            state.get("route") == "web"
            and settings.tavily_api_key
        ):

            tools_used.append("tavily")

        if observation:

            tools_used.append("vision")

        return {

            "answer": state.get("answer", ""),

            "sources": kb_sources + web_sources,

            "tools": tools_used,

            "conversation_id": thread_id

        }

    except HTTPException:

        raise

    except Exception as exc:

        print(
            "Chat error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "AI service failed. Check server logs, "
                "credentials, Pinecone index, and connectivity."
            )
        ) from exc


# ============================================================
# AUDIO TRANSCRIPTION
# ============================================================

@app.post("/api/transcribe")
async def transcribe(

    file: UploadFile = File(...),

    authorization: str | None = Header(
        default=None
    )
):

    auth(authorization)

    if not settings.openai_api_key:

        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured."
        )

    data = await file.read(
        MAX_AUDIO_BYTES + 1
    )

    if len(data) > MAX_AUDIO_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Audio exceeds 10 MB."
        )

    if not data:

        raise HTTPException(
            status_code=400,
            detail="Audio file is empty."
        )

    audio = io.BytesIO(data)

    audio.name = file.filename or "voice.webm"

    try:

        client = OpenAI(
            api_key=settings.openai_api_key
        )

        result = client.audio.transcriptions.create(

            model=settings.openai_whisper_model,

            file=audio
        )

        return {
            "text": result.text
        }

    except Exception as exc:

        print(
            "Transcription error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Speech transcription unavailable."
        ) from exc

    finally:

        await file.close()


# ============================================================
# TEXT TO SPEECH
# ============================================================

@app.post("/api/speak")
def speak(

    payload: SpeakRequest,

    authorization: str | None = Header(
        default=None
    )
):

    auth(authorization)

    if not settings.openai_api_key:

        raise HTTPException(
            status_code=503,
            detail="OpenAI API key is not configured."
        )

    try:

        client = OpenAI(
            api_key=settings.openai_api_key
        )

        speech = client.audio.speech.create(

            model=settings.openai_tts_model,

            voice="alloy",

            input=payload.text
        )

        return Response(

            content=speech.content,

            media_type="audio/mpeg"
        )

    except Exception as exc:

        print(
            "Speech synthesis error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Speech synthesis unavailable."
        ) from exc
