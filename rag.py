import os
import chromadb
from pypdf import PdfReader

# --------------------------------
# 1. Initialize ChromaDB
# --------------------------------

client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_or_create_collection(
    name="my_documents"
)


# --------------------------------
# 2. Read PDF and TXT documents
# --------------------------------

def load_documents():

    documents = []

    folder = "./documents"

    if not os.path.exists(folder):
        os.makedirs(folder)

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        if filename.lower().endswith(".pdf"):

            reader = PdfReader(path)

            for page_number, page in enumerate(reader.pages):

                text = page.extract_text()

                if text and text.strip():

                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_number + 1
                    })

        elif filename.lower().endswith(".txt"):

            with open(path, "r", encoding="utf-8") as file:

                text = file.read()

                if text.strip():

                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": 1
                    })

    return documents


# --------------------------------
# 3. Split documents into chunks
# --------------------------------

def create_chunks(text, chunk_size=500, overlap=50):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# --------------------------------
# 4. Store document embeddings
# --------------------------------

def process_documents():

    documents = load_documents()

    all_chunks = []
    all_ids = []
    all_metadata = []

    for document_index, document in enumerate(documents):

        chunks = create_chunks(document["text"])

        for chunk_index, chunk in enumerate(chunks):

            chunk_id = f"{document_index}_{chunk_index}"

            all_chunks.append(chunk)
            all_ids.append(chunk_id)

            all_metadata.append({
                "source": document["source"],
                "page": document["page"]
            })

    if not all_chunks:

        print("No documents found in documents folder.")
        return

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadata
    )

    print("Documents successfully stored in ChromaDB!")
    print("Total chunks:", len(all_chunks))


# --------------------------------
# 5. Retrieve relevant information
# --------------------------------

def retrieve_context(question):

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(3, collection.count())
    )

    return results["documents"][0]


# --------------------------------
# 6. Test the RAG system
# --------------------------------

if __name__ == "__main__":

    process_documents()

    question = input("Ask a question about your documents: ")

    context = retrieve_context(question)

    print("\nRetrieved Information:")

    for item in context:
        print("\n", item)