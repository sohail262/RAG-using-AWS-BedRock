import os
import boto3
import streamlit as st
from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.chat_models import BedrockChat
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS

# ---------------------------
# AWS Bedrock Configuration
# ---------------------------
REGION = "us-east-1"
bedrock_client = boto3.client(service_name="bedrock-runtime", region_name=REGION)

# Embeddings model (for vector store)
bedrock_embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    client=bedrock_client,
    region_name=REGION
)

# ---------------------------
# Data Ingestion
# ---------------------------
def data_ingestion():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    docs = text_splitter.split_documents(documents)
    return docs

# ---------------------------
# Vector Store
# ---------------------------
def get_vector_store(docs):
    vectorstore_faiss = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore_faiss.save_local("faiss_index")
    return vectorstore_faiss

# ---------------------------
# LLM (Claude 3 Haiku only)
# ---------------------------
def get_claude_llm():
    return BedrockChat(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        client=bedrock_client,
        region_name=REGION,
        model_kwargs={"max_tokens": 512}
    )

# ---------------------------
# Prompt Template
# ---------------------------
prompt_template = """
Human: Use the following pieces of context to provide a
concise answer to the question at the end but use at least 250 words
with detailed explanations. If you don't know the answer,
just say that you don't know — don't make one up.

<context>
{context}
</context>

Question: {question}

Assistant:"""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# ---------------------------
# Query & Response
# ---------------------------
def get_response_llm(llm, vectorstore_faiss, query):
    retriever = vectorstore_faiss.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(query)  # ✅ Correct usage
    
    if not relevant_docs:
        return "No relevant context found in the provided documents."

    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    prompt = PROMPT.format(context=context, question=query)
    response = llm.invoke(prompt)
    return response.content  # ✅ Extract text from AIMessage

# ---------------------------
# Streamlit Frontend
# ---------------------------
def main():
    st.set_page_config(page_title="Chat with PDF using AWS Bedrock 💁")
    st.header("💬 Chat with PDF using AWS Bedrock (Claude 3 Haiku)")

    user_question = st.text_input("Ask a question about your PDF files:")

    with st.sidebar:
        st.title("📚 Document Processing")
        if st.button("🔄 Process PDFs & Build Vector Store"):
            with st.spinner("Reading and indexing PDFs..."):
                try:
                    docs = data_ingestion()
                    if not docs:
                        st.warning("No PDFs found in the 'data' folder!")
                        return
                    get_vector_store(docs)
                    st.success("✅ Vector store created successfully!")
                except Exception as e:
                    st.error(f"Error during ingestion: {e}")

    if st.button("🤖 Get Answer from Claude"):
        if not user_question.strip():
            st.warning("Please enter a question.")
            return

        if not os.path.exists("faiss_index/index.faiss"):
            st.error("❌ Vector store not found. Please click 'Process PDFs' first.")
            return

        with st.spinner("Generating answer with Claude 3 Haiku..."):
            try:
                faiss_index = FAISS.load_local(
                    "faiss_index",
                    bedrock_embeddings,
                    allow_dangerous_deserialization=True
                )
                llm = get_claude_llm()
                answer = get_response_llm(llm, faiss_index, user_question)
                st.write(answer)
                st.success("✅ Done!")
            except Exception as e:
                st.error(f"Error generating response: {e}")

# ---------------------------
# Entry Point
# ---------------------------
if __name__ == "__main__":
    main()