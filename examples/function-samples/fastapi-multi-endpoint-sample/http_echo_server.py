# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import math
import os

import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator


def _env_limit(name, default, cast):
    """Read a non-negative request limit from the environment."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    value = cast(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return value


# Request limits. Each one can be raised or lowered with its environment variable.
MAX_MESSAGE_BYTES = _env_limit("ECHO_MAX_MESSAGE_BYTES", 1024 * 1024, int)
MAX_REPEATS = _env_limit("ECHO_MAX_REPEATS", 10_000, int)
MAX_RESPONSE_BYTES = _env_limit("ECHO_MAX_RESPONSE_BYTES", 16 * 1024 * 1024, int)
MAX_DELAY_SECONDS = _env_limit("ECHO_MAX_DELAY_SECONDS", 60.0, float)
MAX_STREAM_SECONDS = _env_limit("ECHO_MAX_STREAM_SECONDS", 600.0, float)
# Whole request body. JSON escapes can make a message up to six times larger.
MAX_REQUEST_BYTES = _env_limit("ECHO_MAX_REQUEST_BYTES", 8 * 1024 * 1024, int)

# Each server-sent event wraps the message in "data: " and a blank line.
SSE_FRAME_BYTES = len("data: \n\n")


def _body_too_large():
    return HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                         f"request body is over {MAX_REQUEST_BYTES} bytes")


class RequestBodyLimit:
    """Reject a request body over MAX_REQUEST_BYTES before the app reads it all into memory."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        received = 0

        async def limited_receive():
            nonlocal received
            if declared.isdigit() and int(declared) > MAX_REQUEST_BYTES:
                raise _body_too_large()
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_REQUEST_BYTES:
                raise _body_too_large()
            return message

        await self.app(scope, limited_receive, send)


app = FastAPI()
app.add_middleware(RequestBodyLimit)


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    # Leave out the rejected input: it can be large, and NaN cannot be encoded as JSON.
    errors = [{"type": e["type"], "loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": errors})

class HealthCheck(BaseModel):
    status: str = "OK"

@app.get("/health", tags=["healthcheck"], summary="Perform a Health Check", response_description="Return HTTP Status Code 200 (OK)", status_code=status.HTTP_200_OK, response_model=HealthCheck)
def get_health() -> HealthCheck:
    return HealthCheck(status="OK")

class Echo(BaseModel):
    message: str
    delay: float = Field(default=0.000001, ge=0, le=MAX_DELAY_SECONDS, allow_inf_nan=False,
                         validate_default=True)
    repeats: int = Field(default=1, ge=0, le=MAX_REPEATS, validate_default=True)
    stream: bool = False

    @model_validator(mode="after")
    def check_limits(self):
        message_bytes = len(self.message.encode("utf-8"))
        if message_bytes > MAX_MESSAGE_BYTES:
            raise ValueError(f"message is {message_bytes} bytes; the limit is {MAX_MESSAGE_BYTES}")
        frame_bytes = SSE_FRAME_BYTES if self.stream else 0
        response_bytes = (message_bytes + frame_bytes) * self.repeats
        if response_bytes > MAX_RESPONSE_BYTES:
            raise ValueError(
                f"response would be {response_bytes} bytes; the limit is {MAX_RESPONSE_BYTES}")
        if self.stream and self.delay * self.repeats > MAX_STREAM_SECONDS:
            raise ValueError(f"stream would last over {MAX_STREAM_SECONDS} seconds")
        return self


@app.post("/echo")
async def echo(echo: Echo):
    if echo.stream:
        async def stream_text():
            for _ in range(echo.repeats):
                await asyncio.sleep(echo.delay)
                yield f"data: {echo.message}\n\n"
        return StreamingResponse(stream_text(), media_type="text/event-stream")
    else:
        await asyncio.sleep(echo.delay)
        return echo.message*echo.repeats

@app.get("/yeet")
async def yeet():
    return "yeet"

@app.get("/query")
async def query_params(name: str = None, age: int = None, active: bool = True):
    response = {
        "message": "Query parameters received",
        "parameters": {
            "name": name,
            "age": age,
            "active": active
        }
    }
    return response


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=int(os.getenv('WORKER_COUNT', 500)))
