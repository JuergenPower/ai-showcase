from pathlib import Path

from .rag import (
    ask_llm_chat,
    build_rag_prompt,
    chunk_text,
    embed_chunks,
    find_similar_chunks,
    get_embedding,
    read_pdf_text,
)


def ask_pdf_questions(pdf_path: str, model: str = "llama3") -> None:
    print("=" * 60)
    print("📄 Minimal RAG PDF QA")
    print("=" * 60)

    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        print(f"File not found: {pdf_path}")
        return

    print("Reading PDF...")
    text = read_pdf_text(pdf_path)
    if not text:
        print("No text extracted from PDF.")
        return

    print("Chunking text...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks.")

    print("Creating embeddings for chunks...")
    embedded_chunks = embed_chunks(chunks, model=model)

    print("Ready. You can now ask questions about the PDF.")
    while True:
        question = input("Question: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break
        if not question:
            continue

        query_embedding = get_embedding(question, model=model)
        relevant_chunks = find_similar_chunks(query_embedding, embedded_chunks, top_k=3)
        messages = build_rag_prompt(question, relevant_chunks)

        answer = ask_llm_chat(messages, model=model)
        print("\nAnswer:")
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    pdf_path_input = input("PDF path: ").strip()
    if pdf_path_input:
        ask_pdf_questions(pdf_path_input)
    else:
        print("No PDF path provided.")
