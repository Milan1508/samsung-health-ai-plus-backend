"""
cloud/auth.py
Cognito JWT authentication dependency for API Gateway HTTP API + FastAPI/Mangum.
Supports local SQLite development (AUTH_MODE=local) and strict single-user
Cognito JWT verification in AWS (AUTH_MODE=cognito).
"""

import os
from typing import Optional

from fastapi import HTTPException, Request, status


def get_auth_mode() -> str:
    """Return 'cognito' when configured or running inside AWS Lambda, else 'local'."""
    explicit = os.environ.get("AUTH_MODE", "").strip().lower()
    if explicit in {"local", "cognito"}:
        return explicit
    if os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return "cognito"
    return "local"


def extract_cognito_sub(request: Request) -> Optional[str]:
    """Read verified Cognito 'sub' injected by API Gateway HTTP API JWT authorizer,
    or verify a Bearer Cognito AccessToken directly via cognito-idp:GetUser
    when invoked via Lambda Function URL (no API Gateway authorizer)."""
    aws_event = request.scope.get("aws.event") or {}
    req_ctx = aws_event.get("requestContext") or {}
    authorizer = req_ctx.get("authorizer") or {}

    # HTTP API v2 puts claims under authorizer.jwt.claims; REST API v1 under authorizer.claims
    jwt_block = authorizer.get("jwt") or {}
    claims = jwt_block.get("claims") or authorizer.get("claims") or {}
    sub = str(claims.get("sub") or "").strip()
    if sub:
        return sub

    # Lambda Function URL fallback: cryptographically verify Bearer AccessToken via AWS Cognito
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token and os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
            try:
                import boto3

                region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-south-1"
                resp = boto3.client("cognito-idp", region_name=region).get_user(AccessToken=token)
                for attr in resp.get("UserAttributes", []):
                    if attr.get("Name") == "sub":
                        verified_sub = str(attr.get("Value") or "").strip()
                        return verified_sub or None
            except Exception:
                return None
    return None


def require_authenticated_user(request: Request) -> str:
    """
    FastAPI dependency enforcing Cognito single-user access in cloud mode
    while preserving local SQLite development mode.
    """
    mode = get_auth_mode()
    if mode == "local":
        return os.environ.get("HEALTH_USER_ID", "local-dev").strip() or "local-dev"

    sub = extract_cognito_sub(request)
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: missing verified Cognito JWT claims.",
        )

    allowed_sub = os.environ.get("ALLOWED_COGNITO_SUB", "").strip()
    if allowed_sub and sub != allowed_sub:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Cognito subject is not authorized for this private deployment.",
        )
    return sub
