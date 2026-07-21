import unittest

from rag import Chunk, DocumentIndex, build_context, chunk_text, normalize_text


class RagTests(unittest.TestCase):
    def test_normalize_text_collapses_whitespace(self):
        self.assertEqual(normalize_text("one\n\n two\tthree"), "one two three")

    def test_chunk_text_preserves_page_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(100))
        chunks = chunk_text(text, page=3, chunk_size=120, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.page == 3 for chunk in chunks))
        self.assertTrue(all(chunk.text for chunk in chunks))

    def test_document_index_ranks_relevant_chunk_first(self):
        chunks = [
            Chunk("Parcel delivery routes are optimized every morning.", 1, 0),
            Chunk("Warehouse inventory is counted at the end of the week.", 2, 0),
        ]
        results = DocumentIndex(chunks).search("How are parcel routes optimized?", top_k=2)
        self.assertEqual(results[0].chunk.page, 1)
        self.assertGreater(results[0].score, 0)

    def test_build_context_includes_page_markers(self):
        chunks = [Chunk("Relevant fact.", 7, 0)]
        result = DocumentIndex(chunks).search("relevant fact", top_k=1)
        self.assertIn("[Page 7]", build_context(result))


if __name__ == "__main__":
    unittest.main()
