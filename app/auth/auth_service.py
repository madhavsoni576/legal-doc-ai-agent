from app.auth.jwt_handler import create_access_token

from app.auth.password import (
    hash_password,
    verify_password
)

from app.db.user_repository import (
    create_user,
    get_user_by_email
)


def register_user(
    db,
    email: str,
    password: str
):

    existing_user = get_user_by_email(
        db=db,
        email=email
    )

    if existing_user:
        raise ValueError(
            "User already exists"
        )

    return create_user(
        db=db,
        email=email,
        password_hash=hash_password(password)
    )


def login_user(
    db,
    email: str,
    password: str
):

    user = get_user_by_email(
        db=db,
        email=email
    )

    if not user:
        raise ValueError(
            "Invalid email or password"
        )

    if not verify_password(
        password,
        user.password_hash
    ):
        raise ValueError(
            "Invalid email or password"
        )

    token = create_access_token(
    user.id
)

    return {
    "user_id": user.id,
    "email": user.email,
    "token": token
}