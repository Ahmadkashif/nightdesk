"""POST /chat: one caller turn in, a stream of events out (server-sent events).

What it is: FastAPI on 127.0.0.1. Events are `tool`, `say` and `done`.
Why it exists: P18 and P16 talk to the brain through this seam. Each `say` is
one whole sentence, ready for text to speech.
"""
from __future__ import annotations

import json
import threading
import time

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

HOST = "127.0.0.1"                       # local only: this demo has no login


class ChatTurn(BaseModel):
    call_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    text: str = Field(min_length=1, max_length=1000)


def create_app(agent) -> FastAPI:
    app = FastAPI(title="Nightdesk")
    one_at_a_time = threading.Lock()     # one model, one prompt cache

    @app.post("/chat")
    def chat(turn: ChatTurn) -> StreamingResponse:
        def events():
            start = time.perf_counter()
            with one_at_a_time:
                for event in agent.handle(turn.call_id, turn.text):
                    event["at_ms"] = round((time.perf_counter() - start) * 1000)
                    yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                finished = agent.traces[turn.call_id].done
            yield f"event: done\ndata: {json.dumps({'call_finished': finished})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/records")
    def records() -> list[dict]:
        return agent.tools.records()

    return app


def start_in_thread(app: FastAPI, port: int):
    """Run the real server in the background, for tests and latency runs."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    return server, thread
