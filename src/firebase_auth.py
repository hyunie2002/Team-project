from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv


load_dotenv(".env.local")
load_dotenv(".env")


class FirebaseAuthError(Exception):
    """Friendly Firebase Authentication error."""


def _env(name: str, default: str = "") -> str:
    return os.getenv(name) or os.getenv(f"VITE_{name}") or default


def is_auth_configured() -> bool:
    return bool(_env("FIREBASE_API_KEY"))


def _request(endpoint: str, email: str, password: str) -> dict[str, Any]:
    api_key = _env("FIREBASE_API_KEY")
    if not api_key:
        raise FirebaseAuthError("FIREBASE_API_KEY가 설정되지 않았습니다.")

    url = f"https://identitytoolkit.googleapis.com/v1/accounts:{endpoint}"
    response = requests.post(
        url,
        params={"key": api_key},
        json={"email": email, "password": password, "returnSecureToken": True},
        timeout=15,
    )
    payload = response.json()
    if response.ok:
        return payload

    error_code = payload.get("error", {}).get("message", "AUTH_ERROR")
    messages = {
        "EMAIL_EXISTS": "이미 가입된 이메일입니다.",
        "EMAIL_NOT_FOUND": "가입되지 않은 이메일입니다.",
        "INVALID_LOGIN_CREDENTIALS": "이메일 또는 비밀번호가 올바르지 않습니다.",
        "INVALID_PASSWORD": "이메일 또는 비밀번호가 올바르지 않습니다.",
        "INVALID_EMAIL": "이메일 형식을 확인하세요.",
        "WEAK_PASSWORD": "비밀번호는 6자 이상이어야 합니다.",
        "OPERATION_NOT_ALLOWED": "Firebase에서 이메일/비밀번호 로그인을 활성화하세요.",
        "CONFIGURATION_NOT_FOUND": "Firebase Authentication 설정이 없습니다. 같은 프로젝트에서 Authentication을 시작하고 Email/Password를 활성화하세요.",
        "TOO_MANY_ATTEMPTS_TRY_LATER": "시도가 너무 많습니다. 잠시 후 다시 시도하세요.",
    }
    raise FirebaseAuthError(messages.get(error_code, f"Firebase 인증 오류: {error_code}"))


def sign_in(email: str, password: str) -> dict[str, Any]:
    return _request("signInWithPassword", email.strip(), password)


def sign_up(email: str, password: str) -> dict[str, Any]:
    return _request("signUp", email.strip(), password)
