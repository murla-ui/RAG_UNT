from rag_cli.llm.gemini_client import GeminiClient


def test_extract_batch_embeddings_handles_current_sdk_batch_shape():
    response = {
        "embedding": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    }

    embeddings = GeminiClient._extract_batch_embeddings(response)

    assert embeddings == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_extract_batch_embeddings_handles_legacy_embeddings_shape():
    response = {
        "embeddings": [
            {"embedding": [0.1, 0.2]},
            {"embedding": {"values": [0.3, 0.4]}},
        ]
    }

    embeddings = GeminiClient._extract_batch_embeddings(response)

    assert embeddings == [[0.1, 0.2], [0.3, 0.4]]


def test_extract_batch_embeddings_handles_google_genai_response_objects():
    class FakeEmbedding:
        def __init__(self, values):
            self.values = values

    class FakeResponse:
        def __init__(self):
            self.embeddings = [FakeEmbedding([0.1, 0.2]), FakeEmbedding([0.3, 0.4])]

    embeddings = GeminiClient._extract_batch_embeddings(FakeResponse())

    assert embeddings == [[0.1, 0.2], [0.3, 0.4]]
