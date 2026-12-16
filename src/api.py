import secrets
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src.config import settings
from src.db import DataAccessError, connect
from src.llm import LLMError
from src.logger import get_logger
from src.reports import (ReportNotFound, ReportNotPending, ask_question, build_default_report_graph, decide,
                         get_report, start_report)

log = get_logger(__name__)
app = FastAPI(title="Sales Insights Assistant")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str | None = Depends(key_header)) -> None:
    expected = settings.api_key
    if not expected or not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing API key")


@app.exception_handler(DataAccessError)
def database_error(request: Request, exc: DataAccessError):
    log.error("Database error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})


@app.exception_handler(LLMError)
def model_error(request: Request, exc: LLMError):
    log.error("Model error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "Model unavailable"})


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class ReportRequest(BaseModel):
    year: int = Field(ge=2024, le=2026)


class CitationOut(BaseModel):
    source: str
    page: int


class AskResponse(BaseModel):
    route: str  # data, policy, report or other
    answer: str
    sql_used: list[str] = []
    citations: list[CitationOut] = []
    thread_id: str | None = None  # set for every request; needed to approve a report
    status: str | None = None  # completed, or pending_approval for a report draft
    draft: str | None = None


class DecisionRequest(BaseModel):
    approved: bool
    feedback: str = Field("", max_length=500)


class ReportResponse(BaseModel):
    thread_id: str
    status: str  # pending_approval, approved or rejected
    revision: int
    draft: str | None = None
    report: str | None = None  # only set once approved


ThreadId = Path(pattern=r"^[0-9a-f]{32}$")


class RegionSales(BaseModel):
    region: str
    orders: int
    revenue: float
    profit: float


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}


@app.get("/sales/summary", tags=["Sales"], response_model=list[RegionSales], dependencies=[Depends(require_key)])
def sales_summary(year: int | None = Query(None, ge=2024, le=2026)):
    # revenue and profit are before returns
    sql = """
        SELECT r.name AS region,
               COUNT(DISTINCT o.order_id) AS orders,
               ROUND(SUM(i.quantity * i.unit_price * (1 - i.discount)), 2) AS revenue,
               ROUND(SUM(i.quantity * (i.unit_price * (1 - i.discount) - i.unit_cost)), 2) AS profit
        FROM order_items i
        JOIN orders o USING (order_id)
        JOIN customers c USING (customer_id)
        JOIN regions r USING (region_id)
        WHERE (:year IS NULL OR strftime('%Y', o.order_date) = CAST(:year AS TEXT))
        GROUP BY r.name
        ORDER BY revenue DESC
    """
    with connect() as con:
        return [dict(row) for row in con.execute(sql, {"year": year})]


@lru_cache
def get_report_graph():
    """The supervisor graph, built on first use."""
    return build_default_report_graph()


@app.post("/ask", tags=["Questions"], response_model=AskResponse, dependencies=[Depends(require_key)])
def ask(body: AskRequest):
    result = ask_question(get_report_graph(), body.question)
    if result["answer"] is None:  # a report request: the draft waits for approval
        result["answer"] = (f"A report draft is ready for approval. Send your decision to "
                            f"/report/{result['thread_id']}/decision.")
    return result


@app.post("/report", tags=["Reports"], response_model=ReportResponse, dependencies=[Depends(require_key)])
def report(body: ReportRequest):
    return start_report(get_report_graph(), body.year)


@app.get("/report/{thread_id}", tags=["Reports"], response_model=ReportResponse, dependencies=[Depends(require_key)])
def report_status(thread_id: str = ThreadId):
    result = get_report(get_report_graph(), thread_id)
    if result is None:
        raise HTTPException(404, "Report not found")
    return result


@app.post("/report/{thread_id}/decision", tags=["Reports"], response_model=ReportResponse, dependencies=[Depends(require_key)])
def report_decision(body: DecisionRequest, thread_id: str = ThreadId):
    try:
        return decide(get_report_graph(), thread_id, body.approved, body.feedback)
    except ReportNotFound:
        raise HTTPException(404, "Report not found")
    except ReportNotPending:
        raise HTTPException(409, "This report is not waiting for a decision")