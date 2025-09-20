# -*- coding: utf-8 -*-
"""
server.py — FastAPI cho pipeline biên tập (không có tuỳ chọn runtime)
- TẤT CẢ phụ thuộc vào hằng số trong Config.py:
    + USE_OLLAMA: bool
    + OLLAMA_MODEL, OLLAMA_API_URL
    + OPENAI_MODEL, OPENAI_API_URL, OPENAI_API_KEY
- Request CHỈ gửi dữ liệu văn bản:
    + big_text: chuỗi văn bản (đã ghép đoạn bằng \\n\\n), hoặc
    + docx_path: đường dẫn .docx để đọc ra big_text

Luồng:
1) Đọc big_text (trực tiếp hoặc từ file .docx)
2) Khởi tạo registry từ Config.REGISTRY_DICT
3) Chọn đúng 1 LLM duy nhất dựa trên Config.USE_OLLAMA
4) Chạy pipeline (tuần tự) với cùng 1 LLM cho classifier & editor
5) Trả về final_text + audit
"""

from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

import Config
from Registry import PromptRegistry
from pipeline import EditorPipeline
from llm import OpenAIChatLLM, OllamaChatLLM
from docx_load import document_to_big_text

# --- Khởi tạo FastAPI ---
app = FastAPI(title="MucVu Editor Pipeline API", version="1.4.0")


# ====== Schemas ======
class ProcessRequest(BaseModel):
    # KHÔNG có 'provider' hay bất kỳ tuỳ chọn runtime nào khác
    big_text: Optional[str] = Field(None, description="Chuỗi văn bản (đã ghép đoạn bằng \\n\\n).")
    docx_path: Optional[str] = Field(None, description="Đường dẫn file .docx (nếu không gửi big_text).")


class ChunkAudit(BaseModel):
    chunk_id: str
    order: int
    labels: List[str]
    edit_prompt_ids: List[str]
    latency_ms: int


class ProcessResponse(BaseModel):
    final_text: str
    audit: List[ChunkAudit]


# ====== Helper: tạo 1 LLM duy nhất theo Config.py ======
def _make_llm_from_Config():
    """Chọn LLM duy nhất dựa vào Config.USE_OLLAMA (không đọc từ request)."""
    if getattr(Config, "USE_OLLAMA", True):
        # Dùng Ollama cho cả classifier + editor
        return OllamaChatLLM(
            model=Config.OLLAMA_MODEL,
            api_url=Config.OLLAMA_API_URL,
        )
    # Ngược lại dùng OpenAI
    if not getattr(Config, "OPENAI_API_KEY", ""):
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY chưa cấu hình trong Config.py.")
    return OpenAIChatLLM(
        model=Config.OPENAI_MODEL,
        api_key=Config.OPENAI_API_KEY,
        api_url=Config.OPENAI_API_URL,
    )


# ====== Endpoint ======
@app.post("/process", response_model=ProcessResponse)
def process(req: ProcessRequest):
    # 1) Chuẩn bị big_text
    if req.big_text and req.big_text.strip():
        big_text = req.big_text.strip()
    elif req.docx_path and req.docx_path.strip():
        Config.DOCUMENT = req.docx_path.strip()
        try:
            big_text = document_to_big_text()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Lỗi đọc .docx: {e}")
    else:
        raise HTTPException(status_code=400, detail="Thiếu đầu vào. Cần 'big_text' hoặc 'docx_path'.")

    # 2) Registry từ Config (compose: union + global order)
    registry = PromptRegistry.from_dict(Config.REGISTRY_DICT)

    # 3) Tạo 1 LLM duy nhất theo Config
    try:
        llm = _make_llm_from_Config()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi khởi tạo LLM: {e}")

    # 4) Chạy pipeline (tuần tự) với CÙNG 1 llm cho classifier + editor
    pipe = EditorPipeline(classifier_llm=llm, editor_llm=llm, registry=registry)
    try:
        final_text, results = pipe.process(big_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi xử lý pipeline: {e}")

    # 5) Chuẩn hoá audit
    audit = [
        ChunkAudit(
            chunk_id=r.chunk_id,
            order=r.order,
            labels=r.labels,
            edit_prompt_ids=r.edit_prompt_ids,
            latency_ms=r.latency_ms,
        )
        for r in results
    ]
    return ProcessResponse(final_text=final_text, audit=audit)


# (Tuỳ chọn) chạy trực tiếp: python server.py
if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
