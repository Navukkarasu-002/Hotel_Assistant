
import os
import uuid
import shutil

import gradio as gr
import ollama
import chromadb

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from contextlib import asynccontextmanager


os.makedirs("uploads", exist_ok=True)
os.makedirs("chroma_db", exist_ok=True)

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="hotel_documents"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)


def extract_pdf_text(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text.strip()


def split_text(text):

    return splitter.split_text(text)


def generate_embedding(text):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=text
    )

    return response["embeddings"][0]


def upload_hotel_pdfs(file_paths):

    if not file_paths:
        return {
            "message": "Please upload PDF files."
        }

    uploaded_files = []
    total_chunks = 0

    for file_path in file_paths:

        text = extract_pdf_text(file_path)

        if not text:
            continue

        chunks = split_text(text)

        ids = []
        embeddings = []
        documents = []
        metadatas = []

        source_name = os.path.basename(file_path)

        for index, chunk in enumerate(chunks):

            embedding = generate_embedding(chunk)

            ids.append(str(uuid.uuid4()))
            embeddings.append(embedding)
            documents.append(chunk)

            metadatas.append({
                "source": source_name,
                "chunk": index
            })

        if documents:

            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )

            uploaded_files.append(source_name)
            total_chunks += len(chunks)

    return {
        "message": "Hotel documents uploaded successfully",
        "files": uploaded_files,
        "total_files": len(uploaded_files),
        "total_chunks": total_chunks
    }


def search_hotel_documents(query):

    query_embedding = generate_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return "No relevant hotel information found."

    retrieved_context = ""

    for document, metadata in zip(documents, metadatas):

        source = metadata.get("source", "Unknown")

        retrieved_context += (
            f"\nSource: {source}\n"
            f"Content: {document}\n"
        )

    return retrieved_context


def hotel_agent(question):

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_hotel_documents",
                "description": (
                    "Search uploaded hotel PDF documents "
                    "to find relevant hotel information."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Hotel Information Assistant. "
                "Answer questions using information from the "
                "uploaded hotel documents. "
                "Use the search_hotel_documents tool to retrieve "
                "relevant information before answering. "
                "Do not invent hotel details. "
                "If the documents do not contain the answer, "
                "clearly say that the information is not available "
                "in the uploaded documents."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(5):

        response = ollama.chat(
            model=LLM_MODEL,
            messages=messages,
            tools=tools
        )

        messages.append(response.message)

        tool_calls = response.message.tool_calls

        if not tool_calls:
            return response.message.content

        for tool_call in tool_calls:

            tool_name = tool_call.function.name
            arguments = tool_call.function.arguments

            if tool_name == "search_hotel_documents":

                query = arguments.get("query", question)

                result = search_hotel_documents(query)

            else:
                result = "Unknown tool."

            messages.append({
                "role": "tool",
                "name": tool_name,
                "content": result
            })

    return "Unable to generate an answer. Please try again."


class HotelQuestion(BaseModel):
    question: str


app = FastAPI(
    title="Hotel Information Assistant API",
    description="Multi-PDF Hotel RAG Application"
)


@app.get("/")
def home():

    return {
        "message": "Hotel Information Assistant API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "running",
        "stored_chunks": collection.count()
    }


@app.post("/upload-hotel-doc")
async def upload_hotel_doc(
    files: list[UploadFile] = File(...)
):

    file_paths = []

    try:

        for file in files:

            if not file.filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail="Only PDF files are allowed."
                )

            safe_name = os.path.basename(file.filename)

            file_path = os.path.join(
                "uploads",
                f"{uuid.uuid4()}_{safe_name}"
            )

            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            file_paths.append(file_path)

        result = upload_hotel_pdfs(file_paths)

        return result

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        for file in files:
            await file.close()


@app.post("/ask-hotel")
def ask_hotel(data: HotelQuestion):

    if not data.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if collection.count() == 0:

        raise HTTPException(
            status_code=400,
            detail="Please upload hotel PDF documents first."
        )

    try:

        answer = hotel_agent(data.question)

        return {
            "question": data.question,
            "answer": answer
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


def gradio_upload(file_paths):

    if not file_paths:
        return "Please upload hotel PDF files."

    try:

        result = upload_hotel_pdfs(file_paths)

        return str(result)

    except Exception as e:

        return f"Upload error: {str(e)}"


def gradio_ask(question):

    if not question.strip():
        return "Please enter a question."

    if collection.count() == 0:
        return "Please upload hotel PDF documents first."

    try:

        answer = hotel_agent(question)

        return answer

    except Exception as e:

        return f"Error: {str(e)}"


with gr.Blocks(title="Hotel Information Assistant") as demo:

    gr.Markdown(
        "# Hotel Information Assistant"
    )

    gr.Markdown(
        "Upload multiple hotel PDF documents and ask questions."
    )

    with gr.Tab("Upload Hotel PDFs"):

        pdf_files = gr.File(
            label="Upload Multiple Hotel PDFs",
            file_count="multiple",
            file_types=[".pdf"],
            type="filepath"
        )

        upload_button = gr.Button("Upload Documents")

        upload_output = gr.Textbox(
            label="Upload Status",
            lines=5
        )

        upload_button.click(
            fn=gradio_upload,
            inputs=pdf_files,
            outputs=upload_output
        )

    with gr.Tab("Ask Hotel Assistant"):

        question_input = gr.Textbox(
            label="Ask a Question",
            placeholder="Example: What room facilities are available?"
        )

        ask_button = gr.Button("Get Answer")

        answer_output = gr.Textbox(
            label="Hotel Assistant Answer",
            lines=8
        )

        ask_button.click(
            fn=gradio_ask,
            inputs=question_input,
            outputs=answer_output
        )


app = gr.mount_gradio_app(
    app,
    demo,
    path="/gradio"
)
