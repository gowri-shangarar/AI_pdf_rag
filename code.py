import gradio as gr
from pypdf import PdfReader
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline

#model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
qa_pipeline = pipeline("question-answering")

pdf_chunks = []
index = None


#read
def read_pdf(file):
    text = ""
    reader = PdfReader(file.name)

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


#split text
def split_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

#process pdf
def process_pdf(file):
    global pdf_chunks, index

    text = read_pdf(file)
    pdf_chunks = split_text(text)

    embeddings = embed_model.encode(pdf_chunks)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return "PDF Uploaded Successfully"


#question
def ask_question(question):
    global pdf_chunks, index

    if index is None:
        return "Upload PDF First"

    q_embedding = embed_model.encode([question])

    D, I = index.search(np.array(q_embedding), k=2)

    context = ""
    for idx in I[0]:
        context += pdf_chunks[idx] + " "

    result = qa_pipeline(question=question, context=context)

    return result["answer"]


with gr.Blocks() as demo:
    gr.Markdown("# 📘 PDF RAG Chatbot")

    file = gr.File(label="Upload PDF")
    btn1 = gr.Button("Process PDF")
    msg = gr.Textbox()

    btn1.click(process_pdf, inputs=file, outputs=msg)

    question = gr.Textbox(label="Ask Question")
    btn2 = gr.Button("Ask")
    answer = gr.Textbox(label="Answer")

    btn2.click(ask_question, inputs=question, outputs=answer)

demo.launch()