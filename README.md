# AI chatbot that answers only from your documents (working demo)

Live: https://mehmoodzafar.github.io/docs-answer-bot-demo/

A retrieval-augmented (RAG) answer bot for a sample home services business (made up, test data).

- Documents are split into short passages.
- A question is matched by keywords (BM25) and, if switched on, by meaning (all-MiniLM-L6-v2 embeddings, run in the browser with Transformers.js).
- The answer is built only from the best passages, with the source shown and the matching words marked.
- If the best match is too weak, it refuses and hands off to a person instead of guessing.
- Optional: answers written by Gemini with the visitor's own key. The model only sees the matching passages and must reply NOT_FOUND if they don't hold the answer.
- Add your own text or .txt/.md files. Nothing leaves the browser (except the Gemini call if you add a key).

Tests: `npm test` (Node 20+).

In a client build the same steps run on a server, documents can be PDF, Word or a website, and passages live in a vector database (pgvector, Pinecone, etc.).

Built by Mehmood Zafar.
