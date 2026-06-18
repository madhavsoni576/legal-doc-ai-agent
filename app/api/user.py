from fastapi import APIRouter
from fastapi import Depends

from app.auth.dependencies import (
    get_current_user
)

router = APIRouter(
    prefix="/user",
    tags=["User"]
)


@router.get("/me")
def me(
    user_id: int = Depends(
        get_current_user
    )
):
    return {
        "user_id": user_id
    }