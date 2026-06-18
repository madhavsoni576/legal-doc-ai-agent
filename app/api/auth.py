from fastapi import APIRouter

from app.schemas.auth_schema import (
    RegisterRequest,
    LoginRequest
)

from app.db.database import SessionLocal

from app.auth.auth_service import (
    register_user,
    login_user
)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


@router.post("/register")
def register(
    request: RegisterRequest
):
    db = SessionLocal()

    try:
        user = register_user(
            db=db,
            email=request.email,
            password=request.password
        )

        return {
            "id": user.id,
            "email": user.email
        }

    finally:
        db.close()


@router.post("/login")
def login(
    request: LoginRequest
):
    db = SessionLocal()

    try:
        return login_user(
            db=db,
            email=request.email,
            password=request.password
        )

    finally:
        db.close()