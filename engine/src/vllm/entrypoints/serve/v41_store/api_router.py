# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE admin routes: list the store's entries
and drop a pinned entry by its key. Attached only with the store on. Keys are
opaque names the client chose."""

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import JSONResponse

router = APIRouter()


async def _admin(raw_request: Request, action: str, key: str | None):
    core = raw_request.app.state.engine_client.engine_core
    return await core.call_utility_async("v41_store_admin", action, key)


@router.get("/v41/store")
async def list_store(raw_request: Request):
    """Every entry (key or entry id, kind, prompt length in tokens, RAM and
    disk bytes, when saved, when last hit, tier), the pools and the counters."""
    return JSONResponse(await _admin(raw_request, "list", None))


@router.post("/v41/store/drop")
async def drop_pin(raw_request: Request, key: str = Query(...)):
    """Drop the pinned entry of ``key`` from RAM and disk; 404 if none."""
    from vllm.v1.core.sched.v41_store import parse_pin_key

    try:
        parse_pin_key(key)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    result = await _admin(raw_request, "drop", key)
    return JSONResponse(result, status_code=200 if result["dropped"] else 404)


def attach_router(app: FastAPI):
    app.include_router(router)
