# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TWICE: read or change, on the running server, whether a request that says
nothing thinks twice. ``tools/v41/think-twice on|off|status`` is the command for a person.
Attached only with an add-on loaded."""

from typing import Literal

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

PATH = "/v41/think-twice"
router = APIRouter()


async def _ask(raw_request: Request, action: str) -> JSONResponse:
    core = raw_request.app.state.engine_client.engine_core
    return JSONResponse(await core.call_utility_async("v41_twice_admin", action))


@router.get(PATH)
async def status(raw_request: Request) -> JSONResponse:
    """The default, the add-on's folder and how many requests came with on and with off."""
    return await _ask(raw_request, "status")


@router.post(PATH + "/{action}")
async def change(raw_request: Request, action: Literal["on", "off"]) -> JSONResponse:
    """The default for every request that arrives from now on and says nothing."""
    return await _ask(raw_request, action)


def attach_router(app: FastAPI) -> None:
    app.include_router(router)
