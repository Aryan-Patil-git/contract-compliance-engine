"""FastAPI service for the Contract & Compliance Review Engine."""

from __future__ import annotations

import json
from typing import Dict, Iterator
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .pipeline import ContractCompliancePipeline, SystemVariant
from .policy import DEFAULT_PLAYBOOK
from .schemas import ContractReviewResult, HumanSignOff
from .security import ExportGateError, TenantAccessError

app = FastAPI(title="Contract & Compliance Review Engine", version="0.1.0")
pipeline = ContractCompliancePipeline()
_STORE: Dict[str, ContractReviewResult] = {}


class ReviewRequest(BaseModel):
    contract_id: str
    document_path: str
    system_id: SystemVariant = "B7"
    user_instructions: str = ""


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "playbook_version": pipeline.playbook_version}


@app.get("/playbook")
def get_playbook() -> Dict[str, object]:
    return {k: v.model_dump() for k, v in DEFAULT_PLAYBOOK.items()}


@app.post("/review", response_model=ContractReviewResult)
def review_contract(
    req: ReviewRequest,
    x_tenant_id: str = Header(default="default"),
) -> ContractReviewResult:
    try:
        result = pipeline.review(
            document_path=req.document_path,
            contract_id=req.contract_id,
            system_id=req.system_id,
            tenant_id=x_tenant_id,
            user_instructions=req.user_instructions,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _STORE[req.contract_id] = result
    return result


@app.post("/review/stream")
def review_contract_stream(
    req: ReviewRequest,
    x_tenant_id: str = Header(default="default"),
) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming endpoint emitting stage progress and final review."""

    def event_stream() -> Iterator[str]:
        yield f"event: stage\ndata: {json.dumps({'stage': 'ingestion_and_segmentation'})}\n\n"
        result = pipeline.review(
            document_path=req.document_path,
            contract_id=req.contract_id,
            system_id=req.system_id,
            tenant_id=x_tenant_id,
            user_instructions=req.user_instructions,
        )
        _STORE[req.contract_id] = result
        yield f"event: stage\ndata: {json.dumps({'stage': 'policy_and_redlines', 'findings': len(result.policy_findings)})}\n\n"
        yield f"event: complete\ndata: {result.model_dump_json()}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/signoff")
def record_signoff(
    signoff: HumanSignOff,
    x_tenant_id: str = Header(default="default"),
) -> Dict[str, str]:
    result = _STORE.get(signoff.contract_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Contract review not found.")
    if result.tenant_id != x_tenant_id:
        raise HTTPException(status_code=403, detail="Cross-tenant sign-off forbidden.")
    pipeline.signoff_registry.record_signoff(x_tenant_id, signoff)
    return {"status": "recorded", "contract_id": signoff.contract_id}


@app.get("/export/{contract_id}")
def export_contract(
    contract_id: str,
    x_tenant_id: str = Header(default="default"),
) -> Dict[str, object]:
    result = _STORE.get(contract_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Contract review not found.")
    try:
        return pipeline.signoff_registry.export_or_raise(x_tenant_id, result)
    except TenantAccessError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ExportGateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
