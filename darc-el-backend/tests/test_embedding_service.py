import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

embedding_module = importlib.import_module("service.embedding_service")
neo4j_module = importlib.import_module("service.neo4j_document_service")
document_ingestion = importlib.import_module("core.document_ingestion")
EmbeddingService = embedding_module.EmbeddingService
Neo4jDocumentService = neo4j_module.Neo4jDocumentService
DocumentChunk = document_ingestion.DocumentChunk
DocumentIngestionRecord = document_ingestion.DocumentIngestionRecord

NOMIC = "nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0"


def fake_client():
    """An OpenAI-style client whose vectors encode the input position and length."""
    client = MagicMock()

    def create(model, input):
        # Return items out of order to check the service re-sorts by index.
        items = [
            SimpleNamespace(index=i, embedding=[float(i), float(len(text))])
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(items)))

    client.embeddings.create.side_effect = create
    return client


class EmbeddingServiceTests(unittest.TestCase):
    def test_documents_and_queries_get_nomic_prefixes(self):
        client = fake_client()
        service = EmbeddingService(model_name=NOMIC, client=client)

        service.embed_documents(["alpha"])
        service.embed_query("beta")

        calls = client.embeddings.create.call_args_list
        self.assertEqual(calls[0].kwargs["input"], ["search_document: alpha"])
        self.assertEqual(calls[1].kwargs["input"], ["search_query: beta"])
        self.assertEqual(calls[0].kwargs["model"], NOMIC)

    def test_non_nomic_models_get_no_prefix(self):
        client = fake_client()
        service = EmbeddingService(model_name="text-embedding-3-small", client=client)

        service.embed_query("beta")

        self.assertEqual(client.embeddings.create.call_args.kwargs["input"], ["beta"])

    def test_batches_requests_and_keeps_input_order(self):
        client = fake_client()
        service = EmbeddingService(model_name=NOMIC, client=client, batch_size=2)

        vectors = service.embed_documents(["a", "b", "c"])

        self.assertEqual(client.embeddings.create.call_count, 2)
        # Index restarts per batch; order within each batch is restored.
        self.assertEqual([v[0] for v in vectors], [0.0, 1.0, 0.0])

    def test_rejects_vector_count_mismatch(self):
        client = MagicMock()
        client.embeddings.create.return_value = SimpleNamespace(data=[])
        service = EmbeddingService(model_name=NOMIC, client=client)

        with self.assertRaises(RuntimeError):
            service.embed_documents(["a"])

    def test_embed_records_sets_chunk_embeddings(self):
        record = DocumentIngestionRecord(
            file_name="a.txt",
            content_type="text/plain",
            source_type="text",
            chunks=[DocumentChunk(index=0, text="x"), DocumentChunk(index=1, text="yy")],
        )
        service = EmbeddingService(model_name=NOMIC, client=fake_client())

        count = service.embed_records([record])

        self.assertEqual(count, 2)
        self.assertEqual([chunk.embedding[0] for chunk in record.chunks], [0.0, 1.0])

    def test_client_is_resolved_by_embedding_model_name(self):
        registry = MagicMock()
        registry.embedding_model = NOMIC
        registry.get_client.return_value = fake_client()
        service = EmbeddingService(llm_client_service=registry)

        service.embed_query("q")

        self.assertEqual(service.model_name, NOMIC)
        registry.get_client.assert_called_once_with(model_name=NOMIC)

    def test_requires_a_model(self):
        with self.assertRaises(ValueError):
            EmbeddingService(client=fake_client())


class Neo4jVectorHelpersTests(unittest.TestCase):
    def _record(self, *embeddings):
        return DocumentIngestionRecord(
            file_name="a.txt",
            content_type="text/plain",
            source_type="text",
            chunks=[
                DocumentChunk(index=i, text="t", embedding=embedding)
                for i, embedding in enumerate(embeddings)
            ],
        )

    def test_embedding_dimensions(self):
        self.assertEqual(Neo4jDocumentService._embedding_dimensions([self._record(None)]), 0)
        self.assertEqual(
            Neo4jDocumentService._embedding_dimensions([self._record([0.1, 0.2], [0.3, 0.4])]),
            2,
        )
        with self.assertRaises(ValueError):
            Neo4jDocumentService._embedding_dimensions([self._record([0.1], [0.2, 0.3])])

    def test_vector_index_statement(self):
        statement = Neo4jDocumentService._vector_index_statement(768)
        self.assertIn("IF NOT EXISTS", statement)
        self.assertIn("`vector.dimensions`: 768", statement)
        self.assertIn("'cosine'", statement)


if __name__ == "__main__":
    unittest.main()
