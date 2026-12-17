import os
import time
import wave
import struct
import tempfile
import base64
from io import BytesIO

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"

def test(name, fn):
    print(f"\n{'='*65}\nTEST: {name}\n{'='*65}")
    start = time.time()
    try:
        result = fn()
        print(f"{PASS} {name} ({time.time()-start:.2f}s)")
        if result is not None:
            print(result)
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"Error: {type(e).__name__}: {e}")

def required(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is missing from .env")
    return value

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

print("\nMEDGUIDE AI - PROVIDER DIAGNOSTICS")
print("Python:", __import__("sys").version)
print("Working directory:", os.getcwd())

nvidia_key = os.getenv("NVIDIA_API_KEY")
openai_key = os.getenv("OPENAI_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")

chat_model = os.getenv(
    "NVIDIA_CHAT_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b"
)
vision_model = os.getenv(
    "NVIDIA_VISION_MODEL",
    "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
embedding_model = os.getenv(
    "OPENAI_EMBED_MODEL",
    "text-embedding-3-small"
)

print("\nCONFIGURATION")
for name, value in [
    ("NVIDIA_API_KEY", nvidia_key),
    ("OPENAI_API_KEY", openai_key),
    ("PINECONE_API_KEY", pinecone_key),
    ("TAVILY_API_KEY", tavily_key),
]:
    print(f"{name}: {'Configured' if value else 'MISSING'}")

print("Chat model:", chat_model)
print("Vision model:", vision_model)
print("Embedding model:", embedding_model)

# --------------------------------------------------
# NVIDIA CLIENT
# --------------------------------------------------

nvidia = None

def init_nvidia():
    global nvidia
    nvidia = OpenAI(
        api_key=required("NVIDIA_API_KEY"),
        base_url=os.getenv(
            "NVIDIA_BASE_URL",
            "https://integrate.api.nvidia.com/v1"
        ),
        timeout=90
    )
    return "NVIDIA OpenAI-compatible client initialized"

test("NVIDIA API CLIENT", init_nvidia)

def nvidia_chat():
    response = nvidia.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "user", "content": "Reply with exactly: NEMOTRON_WORKING"}
        ],
        max_tokens=40
    )
    return response.choices[0].message.content

test("NVIDIA NEMOTRON CHAT GENERATION", nvidia_chat)

# --------------------------------------------------
# NVIDIA VISION
# --------------------------------------------------

def nvidia_vision():
    # A valid 1x1 PNG image, used to test image-input support.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXioAAAAASUVORK5CYII="
    )

    image_url = "data:image/png;base64," + base64.b64encode(png).decode()

    response = nvidia.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this image briefly."
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url}
                    }
                ]
            }
        ],
        max_tokens=100
    )
    return response.choices[0].message.content

test("NVIDIA VISION / IMAGE INPUT", nvidia_vision)

# --------------------------------------------------
# OPENAI EMBEDDINGS
# --------------------------------------------------

openai_client = None

def init_openai():
    global openai_client
    openai_client = OpenAI(
        api_key=required("OPENAI_API_KEY"),
        timeout=60
    )
    return "OpenAI client initialized"

test("OPENAI API CLIENT", init_openai)

def embedding_test():
    response = openai_client.embeddings.create(
        model=embedding_model,
        input=["Medical document embedding diagnostic test."]
    )
    vector = response.data[0].embedding
    print("Embedding dimension:", len(vector))
    print("First 5 values:", vector[:5])

    if len(vector) != 1536:
        raise ValueError(
            f"Expected 1536 dimensions, received {len(vector)}"
        )
    return "Embedding generated; Pinecone dimension compatible."

test("OPENAI EMBEDDINGS - 1536 DIMENSIONS", embedding_test)

# --------------------------------------------------
# PINECONE
# --------------------------------------------------

def pinecone_test():
    from pinecone import Pinecone

    pc = Pinecone(api_key=required("PINECONE_API_KEY"))
    index_name = os.getenv(
        "PINECONE_INDEX",
        "medical-agent-demo"
    )

    indexes = pc.list_indexes()
    names = [item["name"] for item in indexes]

    print("Available indexes:", names)

    if index_name not in names:
        raise ValueError(
            f"Index '{index_name}' does not exist. Create it first."
        )

    description = pc.describe_index(index_name)
    print("Index dimension:", description.dimension)
    print("Index status:", description.status)

    if description.dimension != 1536:
        raise ValueError("Pinecone dimension mismatch!")

    return "Pinecone authentication and index verified."

test("PINECONE CONNECTION AND INDEX", pinecone_test)

# --------------------------------------------------
# TAVILY SEARCH
# --------------------------------------------------

def tavily_test():
    from tavily import TavilyClient

    client = TavilyClient(api_key=required("TAVILY_API_KEY"))
    response = client.search(
        query="WHO hypertension guidelines",
        max_results=1
    )
    return f"Search results returned: {len(response.get('results', []))}"

test("TAVILY WEB SEARCH", tavily_test)

# --------------------------------------------------
# OPENAI WHISPER SPEECH-TO-TEXT
# --------------------------------------------------

def whisper_test():
    # Generate a short valid WAV file for API compatibility testing.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name

    try:
        with wave.open(path, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(
                b"".join(struct.pack("<h", 0) for _ in range(16000))
            )

        with open(path, "rb") as audio:
            result = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio
            )
        return f"Transcription endpoint responded: {result.text!r}"
    finally:
        os.remove(path)

test("OPENAI WHISPER SPEECH-TO-TEXT", whisper_test)

# --------------------------------------------------
# OPENAI TEXT-TO-SPEECH
# --------------------------------------------------

def tts_test():
    response = openai_client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input="Medical assistant diagnostic test."
    )
    audio = response.read()
    if not audio:
        raise ValueError("Empty audio response")
    return f"Audio generated: {len(audio)} bytes"

test("OPENAI TEXT-TO-SPEECH", tts_test)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "="*65)
print("DIAGNOSTIC TESTS COMPLETED")
print("="*65)
print("Review every PASS, FAIL and SKIP above.")
print("A successful provider test does not validate medical accuracy.")
