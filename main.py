import os
import sys
import torch
import pickle
import warnings

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 불필요한 경고 메시지 숨김
warnings.filterwarnings("ignore")

load_dotenv()

# API 키 확인
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    print("❌ 오류: .env 파일에서 OPENROUTER_API_KEY를 찾을 수 없습니다.")
    sys.exit(1)

# 설정
PAGE_OFFSET = 0  # PDF 페이지와 실제 문서 페이지 간의 차이 보정
PERSIST_DIRECTORY = "./chroma_db"
BM25_PICKLE_PATH = "./bm25_retriever.pkl"

def format_docs_with_page(docs):
    """검색된 문서의 메타데이터를 활용해 [출처: X쪽] 형식을 추가합니다."""
    formatted = []
    for doc in docs:
        file_page_idx = doc.metadata.get('page', 0)
        real_page_num = file_page_idx + 1 - PAGE_OFFSET
        if real_page_num < 1:
            real_page_num = file_page_idx + 1
        formatted.append(f"[출처: {real_page_num}쪽]\n{doc.page_content}")
    return "\n\n".join(formatted)

def get_retrievers(pdf_path, embeddings):
    """
    벡터 검색기(Chroma)와 키워드 검색기(BM25)를 초기화합니다.
    기존 데이터가 있으면 로드하고, 없으면 새로 생성하여 저장합니다.
    """
    
    # 1. 문서 로드 및 텍스트 분할 (필요한 경우에만 수행)
    texts = None
    if not (os.path.exists(PERSIST_DIRECTORY) and os.path.exists(BM25_PICKLE_PATH)):
        print(f"📂 문서 로드 중: {pdf_path}")
        if not os.path.exists(pdf_path):
            print(f"❌ 오류: 파일 {pdf_path}을(를) 찾을 수 없습니다.")
            sys.exit(1)
            
        loader = PyMuPDFLoader(pdf_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        texts = text_splitter.split_documents(documents)
        print(f"✅ 문서 분할 완료: 총 {len(texts)}개의 청크")

    # 2. Chroma 벡터 저장소 설정 (로드 또는 생성)
    if os.path.exists(PERSIST_DIRECTORY) and os.listdir(PERSIST_DIRECTORY):
        print("💾 기존 벡터 저장소(Chroma)를 로드합니다...")
        vectordb = Chroma(
            persist_directory=PERSIST_DIRECTORY, 
            embedding_function=embeddings
        )
    else:
        print("🆕 새로운 벡터 저장소(Chroma)를 생성합니다...")
        vectordb = Chroma.from_documents(
            documents=texts, 
            embedding=embeddings, 
            persist_directory=PERSIST_DIRECTORY
        )

    chroma_retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # 3. BM25 검색기 설정 (Pickle 저장/로드)
    if os.path.exists(BM25_PICKLE_PATH):
        print("💾 기존 BM25 검색기를 로드합니다...")
        with open(BM25_PICKLE_PATH, "rb") as f:
            bm25_retriever = pickle.load(f)
    else:
        print("🆕 새로운 BM25 검색기를 생성하고 저장합니다...")
        bm25_retriever = BM25Retriever.from_documents(texts)
        bm25_retriever.k = 5
        with open(BM25_PICKLE_PATH, "wb") as f:
            pickle.dump(bm25_retriever, f)

    return chroma_retriever, bm25_retriever

def main():
    pdf_path = "2022 개정 교육과정 총론.pdf"
    
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🚀 시스템 시작 (디바이스: {device})")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )

    # 검색기 초기화
    chroma_retriever, bm25_retriever = get_retrievers(pdf_path, embeddings)
    
    # 앙상블 검색기 (BM25 + Chroma)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[0.4, 0.6]
    )

    # LLM 초기화
    llm = ChatOpenAI(
        model="x-ai/grok-4.1-fast:free", # 무료 모델 사용 (가용성 변동 가능)
        openai_api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )

    # 프롬프트 템플릿 정의
    prompt = ChatPromptTemplate.from_template("""
    당신은 '2022 개정 교육과정' 전문가입니다. 
    반드시 아래 <context>에 제공된 내용만을 바탕으로 답변하세요.

    [답변 규칙]
    1. 질문에 대한 답변을 명확하게 서술하십시오.
    2. 답변의 끝에는 문맥(context)에 명시된 **[출처: X쪽]**을 그대로 인용하여 표기하십시오.
    3. 문맥에 정보가 없다면 솔직하게 "정보가 없습니다"라고 답하십시오.
    
    <context>
    {context}
    </context>

    질문: {question}
    """)

    # RAG 체인 구성 (LCEL)
    rag_chain = (
        {"context": ensemble_retriever | format_docs_with_page, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n💬 대화 준비 완료! (종료: 'exit')")

    while True:
        query = input("\n질문: ")
        if query.lower() in ['exit', 'quit', 'q']:
            print("시스템을 종료합니다. 안녕히 가세요!")
            break
        if not query.strip():
            continue

        print("생각 중...", end="", flush=True)
        try:
            print("\r답변: ", end="", flush=True)
            full_response = ""
            
            # 스트리밍 응답 출력
            for chunk in rag_chain.stream(query):
                print(chunk, end="", flush=True)
                full_response += chunk
            print("\n")
            
            # 참고 문서 정보 출력
            print("─" * 20 + " [참고한 문서 페이지] " + "─" * 20)
            retrieved_docs = ensemble_retriever.invoke(query)
            seen_pages = set()
            for doc in retrieved_docs:
                real_idx = doc.metadata.get('page', 0)
                display_page = real_idx + 1 - PAGE_OFFSET
                
                if display_page not in seen_pages:
                    print(f"• PDF {real_idx + 1}번째 장 (문서 표기: {display_page}쪽)")
                    seen_pages.add(display_page)
            print("─" * 60)

        except Exception as e:
            print(f"\n❌ 에러 발생: {e}")

if __name__ == "__main__":
    main()