"""Scaffold gallery routes: the read side of the gallery.

The gallery shows the artifacts the agent runs and the operator's own copies of
them. It writes nothing; an artifact becomes the operator's through
``osprey scaffold claim`` and the next ``osprey build``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from osprey.interfaces.web_terminal.scaffold_gallery_service import ScaffoldGalleryService

router = APIRouter()


def _scaffold_service(request: Request) -> ScaffoldGalleryService:
    """Construct a ScaffoldGalleryService from the request's project dir."""
    return ScaffoldGalleryService(Path(request.app.state.project_cwd))


@router.get("/api/scaffold")
async def list_scaffold(request: Request):
    """List all build artifacts with status and summary counts."""
    service = _scaffold_service(request)
    artifacts = service.list_artifacts()
    framework_count = sum(1 for a in artifacts if a["status"] == "framework")
    user_owned_count = sum(1 for a in artifacts if a["status"] == "user-owned")
    return {
        "artifacts": artifacts,
        "summary": {
            "total": len(artifacts),
            "framework": framework_count,
            "user_owned": user_owned_count,
        },
    }


@router.get("/api/scaffold/untracked")
async def list_untracked_scaffold(request: Request):
    """Detect files active in Claude Code but not managed by OSPREY."""
    service = _scaffold_service(request)
    untracked = service.scan_untracked()
    return {"untracked": untracked, "count": len(untracked)}


@router.get("/api/scaffold/{name:path}/framework")
async def get_scaffold_framework(name: str, request: Request):
    """Get the framework-rendered content for an artifact."""
    service = _scaffold_service(request)
    try:
        content = service.get_framework_content(name)
        return {"name": name, "content": content, "source": "framework"}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/api/scaffold/{name:path}/diff")
async def get_scaffold_diff(name: str, request: Request):
    """Get unified diff between framework and override."""
    service = _scaffold_service(request)
    try:
        return service.compute_diff(name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/api/scaffold/{name:path}")
async def get_scaffold(name: str, request: Request):
    """Get artifact content (auto-resolves framework vs override)."""
    service = _scaffold_service(request)
    try:
        result = service.get_content(name)
        result["name"] = name
        return result
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.api_route(
    "/api/scaffold",
    methods=["POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
@router.api_route(
    "/api/scaffold/{rest:path}",
    methods=["POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def refuse_scaffold_write():
    """Answer every authoring verb under the gallery with 404.

    The read routes above match these paths for GET, so without this handler a
    write would answer 405, which says the path still serves some other method.
    The gallery has no write surface, and a 404 says so.
    """
    raise HTTPException(status_code=404, detail="Not Found")
