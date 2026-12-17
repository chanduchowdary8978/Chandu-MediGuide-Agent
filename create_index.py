import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = os.getenv("PINECONE_INDEX", "medical-agent-demo")

existing = [i["name"] for i in pc.list_indexes()]

if index_name not in existing:
    print("Creating Pinecone index...")

    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Index creation requested.")
else:
    print("Index already exists.")

print("\nAvailable indexes:")
for index in pc.list_indexes():
    print(index["name"])

