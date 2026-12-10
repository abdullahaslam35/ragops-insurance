import os
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def init_qdrant_collection(
    host: str | None = None,
    port: int | None = None,
    collection_name: str | None = None,
    vector_size: int | None = None,
    shard_number: int | None = None,
    replication_factor: int | None = None,
    client: QdrantClient | None = None,
) -> bool:
    """Create Qdrant collection and payload indexes if they do not exist.

    Returns True if created, False if already existed.
    """
    host = host or os.getenv("QDRANT_HOST", "localhost")
    port = port or int(os.getenv("QDRANT_PORT", "6333"))
    collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "insurance_policies")
    vector_size = vector_size or int(os.getenv("EMBEDDING_DIMENSION", "384"))
    shard_number = shard_number or int(os.getenv("QDRANT_SHARD_NUMBER", "2"))
    replication_factor = replication_factor or int(os.getenv("QDRANT_REPLICATION_FACTOR", "1"))

    qclient = client or QdrantClient(host=host, port=port, timeout=15.0)
    existing = [c.name for c in qclient.get_collections().collections]
    if collection_name in existing:
        return False

    qclient.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
        ),
        shard_number=shard_number,
        replication_factor=replication_factor,
    )

    for field_name, schema_type in (
        ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
        ("file_hash", qmodels.PayloadSchemaType.KEYWORD),
        ("page_number", qmodels.PayloadSchemaType.INTEGER),
    ):
        qclient.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=schema_type,
        )
    return True


if __name__ == "__main__":
    created = init_qdrant_collection()
    print(f"Qdrant collection initialized (created={created})")
