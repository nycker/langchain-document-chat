import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import app


class LibraryGuideTest(unittest.TestCase):
    def test_retrieval_and_validation(self):
        with patch.dict("os.environ", {"OLLAMA_MODEL": ""}), TestClient(app) as client:
            homepage = client.get("/")
            self.assertEqual(homepage.status_code, 200)
            self.assertIn("@tailwindcss/browser@4", homepage.text)

            response = client.post("/api/ask", json={"question": "How many times can I renew a book?"})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["mode"], "retrieval")
            self.assertIsNone(result["answer"])
            self.assertEqual(result["sources"][0]["section"], "Borrowing and renewals")
            self.assertEqual(result["sources"][0]["stars"], 5)
            self.assertIn("up to two times", result["sources"][0]["excerpt"])

            response = client.post("/api/ask", json={"question": "Is there a swimming pool?"})
            self.assertEqual(response.json()["mode"], "no_match")
            response = client.post("/api/ask", json={"question": "   "})
            self.assertEqual(response.status_code, 422)

    def test_generation_sends_retrieved_context(self):
        from langchain_ollama import ChatOllama

        def mock_chat(request):
            self.assertEqual(request.url.path, "/api/chat")
            self.assertIn(b"up to two times", request.content)
            self.assertIn(b"How many times can I renew a book?", request.content)
            return httpx.Response(200, json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "You can renew a book twice."},
                "done": True,
            })

        with (
            patch.dict("os.environ", {"OLLAMA_MODEL": "test-model"}),
            patch("app.ChatOllama", side_effect=lambda **kwargs: ChatOllama(
                **kwargs | {"client_kwargs": {"transport": httpx.MockTransport(mock_chat)}}
            )),
            TestClient(app) as client,
        ):
            response = client.post("/api/ask", json={"question": "How many times can I renew a book?"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["mode"], "generated")
            self.assertEqual(response.json()["answer"], "You can renew a book twice.")
            self.assertTrue(response.json()["sources"])

    def test_uploads_are_split_and_searched_for_this_question(self):
        with patch.dict("os.environ", {"OLLAMA_MODEL": ""}), TestClient(app) as client:
            uploads = [
                ("files", ("notes.txt", "General material. " * 60 + "\n\nThe observatory opens at dusk.")),
                ("files", ("access.txt", "Observatory visits require a pass.")),
            ]
            response = client.post("/api/ask/files", data={"question": "Observatory dusk"}, files=uploads)
            self.assertEqual(response.status_code, 200)
            sources = response.json()["sources"]
            self.assertEqual({source["filename"] for source in sources}, {"notes.txt", "access.txt"})
            notes = next(source for source in sources if source["filename"] == "notes.txt")
            self.assertEqual(notes["excerpt"], "The observatory opens at dusk.")
            self.assertEqual(
                {source["filename"]: source["stars"] for source in sources},
                {"notes.txt": 5, "access.txt": 3},
            )
            self.assertNotEqual(notes["section"], "Passage 1")

            response = client.post("/api/ask/files", data={"question": "renew a book"}, files=uploads)
            self.assertEqual(response.json()["mode"], "no_match")

            response = client.post("/api/ask", json={"question": "Observatory"})
            self.assertEqual(response.json()["mode"], "no_match")

    def test_upload_validation(self):
        with patch.dict("os.environ", {"OLLAMA_MODEL": ""}), TestClient(app) as client:
            cases = [
                ("question", [("files", ("file.pdf", b"abc"))], 422),
                ("question", [("files", ("file.txt", b"\xff"))], 422),
                ("question", [("files", ("file.txt", b"  "))], 422),
                ("question", [("files", ("file.txt", b"x" * (64 * 1024 + 1)))], 413),
                ("question", [("files", ("file.txt", b"abc"))] * 6, 422),
                ("   ", [("files", ("file.txt", b"abc"))], 422),
            ]
            for question, files, status_code in cases:
                with self.subTest(question=question, filename=files[0][1][0], status=status_code):
                    response = client.post("/api/ask/files", data={"question": question}, files=files)
                    self.assertEqual(response.status_code, status_code, response.text)
