"""Downstream consumer."""

from mod_a import authenticate

def login(user: str) -> str:
    if authenticate(user):
        return "ok"
    return "deny"
