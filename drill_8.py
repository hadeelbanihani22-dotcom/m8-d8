"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
import weaviate
_model = None

def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string.

    Use sentence-transformers' all-MiniLM-L6-v2.

    Hint:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        v = model.encode(text, convert_to_numpy=True).astype(np.float32)
    """
    # TODO: load all-MiniLM-L6-v2 (consider loading once at module level for speed)
    # TODO: encode the text and return as float32 numpy array of shape (384,)
    global _model

    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    embedding = _model.encode(text, convert_to_numpy=True)

    return embedding.astype(np.float32)



def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False.

    Wrap in try/except so a non-running Weaviate returns False rather than
    raising a connection error.
    """
    # TODO: try weaviate.Client(url).is_ready(); return False on any exception
    try:
        import weaviate

        client = weaviate.Client(url)
        return bool(client.is_ready())

    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    """Ingest items into the named class. Return the count of ingested objects.

    Each item is {"title": str, "text": str, "vector": list[float]}.

    If the class does not exist, create it with:
      - properties: title (text), text (text, BM25-indexed)
      - vectorizer: "none"

    Use client.batch (or with client.batch as batch:) and remember to flush.
    Verify the count via:
      client.query.aggregate(class_name).with_meta_count().do()
    """
    # TODO: if class_name not in client.schema, create it (vectorizer "none")
    # TODO: batch-add each item with vector=item["vector"]
    # TODO: flush the batch
    # TODO: query the aggregate count and return it
    # 1. Check if class already exists
    schema = client.schema.get()
    existing_classes = [c["class"] for c in schema.get("classes", [])]

    # 2. Create class if it does not exist
    if class_name not in existing_classes:
        class_schema = {
            "class": class_name,
            "vectorizer": "none",
            "properties": [
                {
                    "name": "title",
                    "dataType": ["text"],
                },
                {
                    "name": "text",
                    "dataType": ["text"],
                },
            ],
        }

        client.schema.create_class(class_schema)

    # 3. Ingest items using batch
    with client.batch as batch:
        for item in items:
            data_object = {
                "title": item["title"],
                "text": item["text"],
            }

            batch.add_data_object(
                data_object=data_object,
                class_name=class_name,
                vector=item["vector"],
            )

    # 4. Count objects after ingest
    result = (
        client.query
        .aggregate(class_name)
        .with_meta_count()
        .do()
    )

    count = result["data"]["Aggregate"][class_name][0]["meta"]["count"]

    return int(count)