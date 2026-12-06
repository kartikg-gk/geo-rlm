"""GeoRLM OpenEnv server.

Run: uvicorn server.app:app --host 0.0.0.0 --port 8000
Env: GEO_RLM_CACHE (default ./cache) holding panos/ and tasks/{train,eval}.jsonl

Standard OpenEnv routes (/reset, /step, /state, /schema, /health, /ws) plus GET /episodes/{id},
the scorer view used by episode drivers and the training taskset.
"""

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from openenv.core.env_server import create_fastapi_app

from server.env import GeoEnv, admin_ok, episode_result
from server.models import GeoAction, GeoObservation


def build_app() -> FastAPI:
    app = create_fastapi_app(GeoEnv, GeoAction, GeoObservation, max_concurrent_envs=256)

    @app.get("/episodes/{episode_id}")
    def get_result(episode_id: str, x_admin_key: str | None = Header(default=None)) -> JSONResponse:
        if not admin_ok(x_admin_key):
            raise HTTPException(status_code=403, detail="admin key required")
        res = episode_result(episode_id)
        if res is None:
            raise HTTPException(status_code=404, detail="unknown episode")
        return JSONResponse(res)

    return app


app = build_app()
