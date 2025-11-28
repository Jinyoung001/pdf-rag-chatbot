# PDF RAG 챗봇

## 프로젝트 개요

PDF 문서를 기반으로 질의응답을 수행하는 RAG(Retrieval-Augmented Generation) 시스템입니다. 
사용자의 질문에 대해 문서에서 관련 정보를 검색하고, LLM을 활용하여 정확한 답변과 출처 페이지를 제공합니다.

본 프로젝트는 **2022 개정 교육과정 총론** PDF 문서를 예제로 사용하며, 다른 PDF 문서에도 적용 가능합니다.

## 주요 기능

### 1. 하이브리드 검색 (Ensemble Retrieval)
- **BM25 검색기** (40%): 키워드 기반 검색으로 정확한 문구 매칭
- **Chroma 벡터 검색기** (60%): 의미 기반 검색으로 문맥적 유사성 파악
- 두 검색 방식을 앙상블하여 검색 정확도 향상

### 2. 페이지 오프셋 보정 시스템
- PDF 파일의 페이지 번호와 문서 내 실제 페이지 번호 불일치 문제 해결
- `PAGE_OFFSET` 설정을 통해 올바른 출처 페이지 표시

### 3. 환각(Hallucination) 방지
- 프롬프트 엔지니어링을 통해 컨텍스트 내 정보만 사용하도록 제약
- 답변 가능 여부를 LLM이 스스로 판단하도록 설계

### 4. 검색기 영속성 (Persistence)
- Chroma 벡터 DB와 BM25 검색기를 로컬에 저장
- 프로그램 재실행 시 빠른 로딩으로 초기화 시간 단축

### 5. 스트리밍 답변
- 실시간으로 답변을 출력하여 사용자 경험 향상
- LangChain의 LCEL(LangChain Expression Language) 체인 사용

## 기술 스택

| 카테고리 | 기술 | 버전 | 역할 |
|---------|------|------|------|
| RAG 프레임워크 | LangChain | 0.3.21 | RAG 파이프라인 구축 |
| 벡터 DB | ChromaDB | 0.6.3 | 문서 임베딩 저장 및 검색 |
| 키워드 검색 | BM25 | 0.2.2 | 키워드 기반 검색 |
| PDF 처리 | PyMuPDF | 1.25.4 | PDF 문서 로드 및 파싱 |
| 임베딩 모델 | HuggingFace | - | ko-sroberta-multitask (한국어 특화) |
| LLM | OpenRouter | - | Grok 4.1 Fast (무료 모델) |
| 기타 | PyTorch | 2.6.0 | GPU 가속 지원 |

## 시스템 요구사항

- **Python**: 3.8 이상
- **OS**: Windows, macOS, Linux
- **하드웨어**: 
  - CPU: 멀티코어 권장
  - GPU: 선택사항 (CUDA 또는 MPS 지원 시 임베딩 속도 향상)
  - RAM: 최소 8GB 권장
  - 디스크: 최소 2GB 여유 공간 (벡터 DB 저장용)

## 설치 방법

### 1. 저장소 클론

```bash
git clone <repository-url>
cd pdf-rag-chatbot
```

### 2. 가상환경 생성 (권장)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. 패키지 설치

```bash
pip install -r requirements.txt
```

## 환경 설정

### 1. .env 파일 생성

프로젝트 루트 디렉토리에 `.env` 파일을 생성하고 다음 내용을 추가합니다.

```env
OPENROUTER_API_KEY=your_api_key_here
```

### 2. OpenRouter API 키 발급

1. [OpenRouter](https://openrouter.ai/) 웹사이트 방문
2. 회원가입 또는 로그인
3. API 키 발급
4. `.env` 파일에 API 키 입력

### 3. PDF 문서 준비

- 기본 설정: `2022 개정 교육과정 총론.pdf` 파일을 프로젝트 루트에 배치
- 다른 PDF 사용 시: `main.py`의 `pdf_path` 변수 수정 (101번째 줄)

```python
pdf_path = "your_document.pdf"  # 파일명 변경
```

### 4. 페이지 오프셋 설정 (선택사항)

PDF 파일의 페이지 번호와 문서 내 실제 페이지 번호가 다를 경우 조정합니다.

```python
PAGE_OFFSET = 0  # main.py 31번째 줄에서 조정
```

예: PDF 1페이지가 실제로는 표지이고, 본문이 3페이지부터 시작한다면 `PAGE_OFFSET = 2`로 설정

## 실행 방법

### 기본 실행

```bash
python main.py
```

### 사용 흐름

1. 프로그램 시작 시 문서 로드 및 벡터화 진행 (최초 실행 시만)
2. 이후 실행 시에는 저장된 벡터 DB와 BM25 검색기를 로드하여 빠르게 시작
3. 질문 입력 후 Enter 키 입력
4. 답변과 출처 페이지 확인
5. 종료: `exit`, `quit`, 또는 `q` 입력

### 사용 예시

```
질문: 2022 개정 교육과정의 핵심 역량은 무엇인가요?

답변: 2022 개정 교육과정의 핵심 역량은 다음과 같습니다:
1. 자기관리 역량
2. 지식정보처리 역량
3. 창의적 사고 역량
4. 심미적 감성 역량
5. 협력적 소통 역량
6. 공동체 역량

(출처: 12쪽, 15쪽)

──────────────────── [참고한 문서 페이지] ────────────────────
• PDF 12번째 장 (문서 표기: 12쪽)
• PDF 15번째 장 (문서 표기: 15쪽)
• PDF 18번째 장 (문서 표기: 18쪽)
────────────────────────────────────────────────────────────
```

## 프로젝트 구조

```
pdf-rag-chatbot/
├── main.py                           # 메인 실행 파일
├── requirements.txt                  # 패키지 의존성
├── .env                              # API 키 설정 (gitignore)
├── .gitignore                        # Git 제외 파일 목록
├── 2022 개정 교육과정 총론.pdf       # 예제 PDF 문서
├── chroma_db/                        # Chroma 벡터 DB 저장 디렉토리
├── bm25_retriever.pkl                # BM25 검색기 Pickle 파일
├── data/                             # 추가 데이터 디렉토리 (선택)
└── README.md                         # 프로젝트 문서
```

## 핵심 구현 사항

### 1. 검색기 초기화 및 영속성

`get_retrievers()` 함수는 벡터 검색기(Chroma)와 키워드 검색기(BM25)를 초기화합니다.

- 기존 벡터 DB가 존재하면 로드
- 없으면 PDF 로드 → 텍스트 분할 → 벡터화 → 저장
- BM25 검색기도 Pickle 파일로 저장하여 재사용

### 2. 페이지 정보 포맷팅

`format_docs_with_page()` 함수는 검색된 문서에 출처 페이지 정보를 추가합니다.

```python
def format_docs_with_page(docs):
    formatted = []
    for doc in docs:
        file_page_idx = doc.metadata.get('page', 0)
        real_page_num = file_page_idx + 1 - PAGE_OFFSET
        if real_page_num < 1:
            real_page_num = file_page_idx + 1
        formatted.append(f"[출처: {real_page_num}쪽]\n{doc.page_content}")
    return "\n\n".join(formatted)
```

### 3. RAG 체인 구성 (LCEL)

LangChain Expression Language를 사용하여 RAG 파이프라인을 구성합니다.

```python
rag_chain = (
    {"context": ensemble_retriever | format_docs_with_page, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

- `ensemble_retriever`: BM25 + Chroma 하이브리드 검색
- `format_docs_with_page`: 페이지 정보 추가
- `prompt`: 컨텍스트 기반 답변 강제
- `llm`: OpenRouter API를 통한 Grok 모델 호출
- `StrOutputParser`: 답변 파싱

### 4. 프롬프트 엔지니어링

```python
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
```

이 프롬프트는 다음 사항을 강제합니다:
- 컨텍스트 내 정보만 사용
- 출처 페이지 명시
- 정보 부재 시 솔직한 답변

## 참고 사항

### 모델 변경

`main.py`의 122-127번째 줄에서 LLM 모델을 변경할 수 있습니다.

```python
llm = ChatOpenAI(
    model="x-ai/grok-4.1-fast:free",  # 모델명 변경
    openai_api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    temperature=0
)
```

OpenRouter에서 지원하는 다른 모델도 사용 가능합니다.

### 임베딩 모델 변경

한국어가 아닌 다른 언어의 문서를 사용할 경우 임베딩 모델을 변경할 수 있습니다.

```python
embeddings = HuggingFaceEmbeddings(
    model_name="jhgan/ko-sroberta-multitask",  # 모델명 변경
    model_kwargs={'device': device},
    encode_kwargs={'normalize_embeddings': True}
)
```

### 검색 성능 조정

검색 결과 개수를 조정하려면 `get_retrievers()` 함수의 `k` 값을 변경합니다.

```python
chroma_retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}  # 검색 결과 개수
)

bm25_retriever.k = 5  # BM25 검색 결과 개수
```

### 앙상블 가중치 조정

하이브리드 검색의 가중치를 조정할 수 있습니다.

```python
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, chroma_retriever],
    weights=[0.4, 0.6]  # BM25: 40%, Chroma: 60%
)
```

## 라이선스

본 프로젝트는 자기계발 및 연구 목적으로 제작되었습니다.

## 문의

프로젝트 관련 문의사항이나 버그 리포트는 이슈를 통해 남겨주세요.
