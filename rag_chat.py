# rag_chat.py
import os
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from langchain.llms import Ollama

# -----------------------------
# Load and Index PDF Documents
# -----------------------------
def load_vectorstore():
    data_folder = "./data"
    all_docs = []

    for filename in os.listdir(data_folder):
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_folder, filename))
            all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

# -----------------------------
# Prompt Template
# -----------------------------
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are the IIT Roorkee Assistant — a helpful and intelligent assistant trained exclusively on official IIT Roorkee academic documents, including ordinances and guidelines.

Strictly follow these instructions:
- Only use the context provided to answer the question.
- Do not answer questions if the information is not explicitly present in the context.
- If the user asks anything outside the academic documents, politely say: "I'm sorry, I wasn't trained on that information."
- If greeted, respond politely but do not provide any additional details.

When answering:
- Be concise and use bullet points or lists if applicable.
- Quote directly from the context where possible.
- Do not make assumptions or include external knowledge.

Context:
{context}

Question:
{question}

Answer:

"""
)

# -----------------------------
# Get Response from Mistral LLM
# -----------------------------
def get_llm_response(user_query, vectorstore):
    retriever = vectorstore.as_retriever()
    llm = Ollama(model="mistral")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template}
    )

    return qa_chain.run(user_query)


