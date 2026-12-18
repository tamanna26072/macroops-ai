"""
MacroOps AI - REST API (FastAPI).

Run from repo root:
    uvicorn api.main:app --reload
Docs (Swagger UI):  http://127.0.0.1:8000/docs

Every endpoint reuses the same tested code as the dashboard and the Copilot
(src/tools.py -> kpi.py, predict.py, rag.py), so numbers are identical everywhere.
"""
import json

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import PROCESSED, ROOT
from src.tools import run_tool

app = FastAPI(
    title="MacroOps AI API",
    version="0.1.0",
    description="Fulfillment and last-mile operations intelligence: KPIs, SLA risk with SHAP "
                "explanations, SOP search (RAG) and an AI Copilot. Data is synthetic.",
)


# ------------------------------------------------------------------ helpers
def call(tool: str, args: dict) -> dict:
    """Run a tool and turn its error text into an HTTP error."""
    data = json.loads(run_tool(tool, args))
    if "error" in data:
        msg = data["error"]
        low = msg.lower()
        code = 404 if ("not found" in low or low.startswith("no ") or "was " in low) else 422
        if "ValidationError" in msg:
            code = 422
        raise HTTPException(status_code=code, detail=msg)
    return data


_copilot = None


def get_copilot():
    global _copilot
    if _copilot is None:
        try:
            from src.copilot import Copilot
            _copilot = Copilot()
            _copilot.warm()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Copilot unavailable: {e}")
    return _copilot


# ------------------------------------------------------------------ models
class CopilotRequest(BaseModel):
    message: str = Field(..., min_length=1, examples=["Which stores have the highest breach rate?"])
    reset: bool = Field(False, description="Clear the chat history before answering")


class CopilotResponse(BaseModel):
    answer: str
    path: str = Field(description="router = rules + tools, llm = model tool calling, memory = memory update")
    tools: list[dict]
    seconds: float
    memory_changes: list[str] = []


# ------------------------------------------------------------------ endpoints
@app.get("/health", tags=["system"])
def health():
    """Which parts of the system are ready."""
    return {
        "status": "ok",
        "master_table": (PROCESSED / "master.parquet").exists(),
        "risk_models": (ROOT / "models" / "meta.json").exists(),
        "risk_scores": (PROCESSED / "risk_scores.parquet").exists(),
        "knowledge_base_index": (ROOT / "chroma_db").exists(),
    }


@app.get("/kpi", tags=["kpi"])
def kpi(store_id: str = Query("", examples=["ST095"], description="Leave empty for all stores"),
        start_date: str = Query("", examples=["2026-09-12"], description="YYYY-MM-DD"),
        end_date: str = Query("", examples=["2026-09-12"], description="YYYY-MM-DD")):
    """Delivery KPIs: on-time %, SLA breach %, severe breach %, cancellation, pick time, peak vs off-peak."""
    return call("get_kpi_summary", {"store_id": store_id, "start_date": start_date, "end_date": end_date})


@app.get("/stores/worst", tags=["kpi"])
def worst_stores(n: int = Query(5, ge=1, le=10)):
    """Stores ranked by SLA breach rate, highest first."""
    return call("worst_stores", {"n": n})


@app.get("/stores/{store_id}", tags=["kpi"])
def store_report(store_id: str):
    """One store: breach rank, staffing, stockouts and its worst hours."""
    return call("store_report", {"store_id": store_id})


@app.get("/risk/top", tags=["risk"])
def top_risk(n: int = Query(5, ge=1, le=10), store_id: str = ""):
    """Delivered orders with the highest predicted breach risk (latest test week)."""
    return call("risky_orders", {"n": n, "store_id": store_id})


@app.get("/risk/{order_id}", tags=["risk"])
def order_risk(order_id: str, stage: int = Query(0, ge=0, le=3, description="0 = latest available stage")):
    """SLA breach probability for one order with the top SHAP reasons.
    Stage 1 = order placed, 2 = picking done, 3 = rider assigned."""
    return call("explain_order_risk", {"order_id": order_id, "stage": stage})


@app.get("/sop", tags=["knowledge"])
def sop_search(q: str = Query(..., min_length=3, examples=["What to do during heavy rain?"])):
    """Semantic search over the 11 SOP documents. Returns the best excerpts with their sources (no LLM)."""
    return call("search_sop", {"question": q})


@app.post("/copilot", response_model=CopilotResponse, tags=["copilot"])
def copilot(req: CopilotRequest):
    """Ask the AI Operations Copilot. Clear data questions are answered by rules + tools (fast);
    open questions and SOP answers use the local LLM (slower)."""
    cp = get_copilot()
    if req.reset:
        cp.reset_chat()
    r = cp.chat(req.message)
    return CopilotResponse(answer=r["answer"], path=r["path"], tools=r["tools"],
                           seconds=r["seconds"], memory_changes=r.get("memory_changes", []))