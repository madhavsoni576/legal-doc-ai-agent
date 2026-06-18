from fastapi import FastAPI



from app.api.health import (
    router as health_router
)

from app.api.auth import (
    router as auth_router
)

from app.api.user import (
    router as user_router
)

from app.api.document import (
    router as document_router
)

from app.api.chat import (
    router as chat_router
)



app = FastAPI(
    title="Legal AI Backend",
    version="1.0.0"
)

app.include_router(
    health_router
)

app.include_router(
    auth_router
)

app.include_router(
    user_router
)

app.include_router(
    document_router
)

app.include_router(
    chat_router 
)