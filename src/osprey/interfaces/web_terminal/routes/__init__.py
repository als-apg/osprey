"""Web Terminal route package.

Splits the monolithic routes module into domain-specific sub-modules.
The composite ``router`` re-exported here is drop-in compatible with the
previous single-file layout.
"""

from __future__ import annotations

from fastapi import APIRouter

from osprey.interfaces.web_terminal.routes.agent_activity import router as agent_activity_router
from osprey.interfaces.web_terminal.routes.agent_turn import router as agent_turn_router
from osprey.interfaces.web_terminal.routes.audit import router as audit_router
from osprey.interfaces.web_terminal.routes.chat import router as chat_router
from osprey.interfaces.web_terminal.routes.chat_attachments import (
    router as chat_attachments_router,
)
from osprey.interfaces.web_terminal.routes.code_review import router as code_review_router
from osprey.interfaces.web_terminal.routes.config import router as config_router
from osprey.interfaces.web_terminal.routes.feedback import router as feedback_router
from osprey.interfaces.web_terminal.routes.files import router as files_router
from osprey.interfaces.web_terminal.routes.memory import router as memory_router
from osprey.interfaces.web_terminal.routes.panel_ops import router as panel_ops_router
from osprey.interfaces.web_terminal.routes.panels import router as panels_router
from osprey.interfaces.web_terminal.routes.proxy import router as proxy_router
from osprey.interfaces.web_terminal.routes.requests import router as requests_router
from osprey.interfaces.web_terminal.routes.scaffold import router as scaffold_router
from osprey.interfaces.web_terminal.routes.session import router as session_router
from osprey.interfaces.web_terminal.routes.session_handoff import (
    router as session_handoff_router,
)
from osprey.interfaces.web_terminal.routes.websocket import router as websocket_router
from osprey.interfaces.web_terminal.routes.write_authorizations import (
    router as write_authorizations_router,
)

router = APIRouter()
router.include_router(panels_router)
router.include_router(panel_ops_router)
router.include_router(agent_activity_router)
router.include_router(agent_turn_router)
router.include_router(audit_router)
router.include_router(session_router)
router.include_router(session_handoff_router)
router.include_router(config_router)
router.include_router(code_review_router)
router.include_router(files_router)
router.include_router(feedback_router)
router.include_router(requests_router)
router.include_router(memory_router)
router.include_router(scaffold_router)
router.include_router(websocket_router)
router.include_router(chat_router)
router.include_router(chat_attachments_router)
router.include_router(proxy_router)
router.include_router(write_authorizations_router)

__all__ = ["router"]
