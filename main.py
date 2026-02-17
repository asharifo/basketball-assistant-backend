from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol

import httpx
import redis.asyncio as redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from jose import JWTError, jwt
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse

# ----------------------------
# Config
# ----------------------------

load_dotenv()


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


APP_ENV = os.getenv("APP_ENV", "production").strip().lower()
DEBUG = env_bool("DEBUG", APP_ENV != "production")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
OPENAI_TIMEOUT_SECONDS = env_int("OPENAI_TIMEOUT_SECONDS", 18)
OPENAI_MAX_RETRIES = env_int("OPENAI_MAX_RETRIES", 2)
OPENAI_MAX_CONCURRENCY = env_int("OPENAI_MAX_CONCURRENCY", 20)

AUTH_REQUIRED = env_bool("AUTH_REQUIRED", True)
AUTH0_DOMAIN = os.getenv("AUTH0_DOMAIN", "").strip()
AUTH0_AUDIENCE = os.getenv("AUTH0_AUDIENCE", "").strip()
AUTH0_ISSUER = os.getenv("AUTH0_ISSUER", f"https://{AUTH0_DOMAIN}/").strip()
AUTH0_REQUIRED_SCOPE = os.getenv("AUTH0_REQUIRED_SCOPE", "").strip()
JWKS_CACHE_SECONDS = env_int("JWKS_CACHE_SECONDS", 3600)
EXPOSE_AUTH_ERRORS = env_bool("EXPOSE_AUTH_ERRORS", False)

REQUEST_TIMEOUT_SECONDS = env_int("REQUEST_TIMEOUT_SECONDS", 25)
MAX_REQUEST_BODY_BYTES = env_int("MAX_REQUEST_BODY_BYTES", 1_000_000)

TRUST_PROXY_HEADERS = env_bool("TRUST_PROXY_HEADERS", True)

RATE_LIMIT_ENABLED = env_bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_GLOBAL = os.getenv("RATE_LIMIT_GLOBAL", "120/minute").strip()
RATE_LIMIT_SHOT_FEEDBACK = os.getenv("RATE_LIMIT_SHOT_FEEDBACK", "30/minute").strip()
RATE_LIMIT_REDIS_URL = os.getenv("RATE_LIMIT_REDIS_URL", "").strip()
RATE_LIMIT_FAIL_OPEN = env_bool("RATE_LIMIT_FAIL_OPEN", False)

ALLOW_ORIGINS = [o.strip() for o in os.getenv("ALLOW_ORIGINS", "*").split(",") if o.strip()]
if not ALLOW_ORIGINS:
    ALLOW_ORIGINS = ["*"]

ALLOWED_HOSTS = [h.strip() for h in os.getenv("ALLOWED_HOSTS", "*").split(",") if h.strip()]
if not ALLOWED_HOSTS:
    ALLOWED_HOSTS = ["*"]

ENABLE_DOCS = env_bool("ENABLE_DOCS", APP_ENV != "production")

if AUTH0_ISSUER and not AUTH0_ISSUER.endswith("/"):
    AUTH0_ISSUER += "/"

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable.")

if AUTH_REQUIRED and (not AUTH0_DOMAIN or not AUTH0_AUDIENCE):
    raise RuntimeError("AUTH_REQUIRED=true but AUTH0_DOMAIN or AUTH0_AUDIENCE is missing.")

if APP_ENV == "production":
    if "*" in ALLOW_ORIGINS:
        raise RuntimeError("ALLOW_ORIGINS cannot be '*' in production.")
    if "*" in ALLOWED_HOSTS:
        raise RuntimeError("ALLOWED_HOSTS cannot be '*' in production.")
    if RATE_LIMIT_ENABLED and not RATE_LIMIT_REDIS_URL:
        raise RuntimeError("RATE_LIMIT_REDIS_URL is required in production when RATE_LIMIT_ENABLED=true.")


# ----------------------------
# Rate limit parsing
# ----------------------------

_RATE_RE = re.compile(r"^\s*(\d+)\s*/\s*(second|minute|hour|day)s?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class RateSpec:
    limit: int
    window_seconds: int


def parse_rate_spec(raw: str) -> RateSpec:
    match = _RATE_RE.match(raw)
    if not match:
        raise RuntimeError(f"Invalid rate format '{raw}'. Use e.g. '30/minute'.")
    count = int(match.group(1))
    unit = match.group(2).lower()
    unit_seconds = {
        "second": 1,
        "minute": 60,
        "hour": 3600,
        "day": 86400,
    }[unit]
    if count <= 0:
        raise RuntimeError("Rate limit count must be > 0.")
    return RateSpec(limit=count, window_seconds=unit_seconds)


GLOBAL_RATE = parse_rate_spec(RATE_LIMIT_GLOBAL)
FEEDBACK_RATE = parse_rate_spec(RATE_LIMIT_SHOT_FEEDBACK)


# ----------------------------
# Auth
# ----------------------------

class AuthError(Exception):
    pass


@dataclass(frozen=True)
class AuthenticatedUser:
    sub: str
    scopes: set[str]
    permissions: set[str]
    claims: Dict[str, Any]


class JWKSCache:
    def __init__(self, jwks_url: str, ttl_seconds: int = 3600) -> None:
        self.jwks_url = jwks_url
        self.ttl_seconds = ttl_seconds
        self._jwks: Optional[Dict[str, Any]] = None
        self._expires_at: float = 0.0
        self._lock = asyncio.Lock()

    async def get(self, http_client: httpx.AsyncClient, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force_refresh and self._jwks is not None and now < self._expires_at:
            return self._jwks

        async with self._lock:
            now = time.time()
            if not force_refresh and self._jwks is not None and now < self._expires_at:
                return self._jwks

            try:
                response = await http_client.get(self.jwks_url, timeout=5.0)
                response.raise_for_status()
                jwks = response.json()
                if "keys" not in jwks or not isinstance(jwks["keys"], list):
                    raise AuthError("Invalid JWKS document.")
                self._jwks = jwks
                self._expires_at = now + self.ttl_seconds
                return jwks
            except Exception as exc:
                # Stale-while-error fallback to avoid auth outage on transient JWKS failures.
                if self._jwks is not None:
                    return self._jwks
                raise AuthError(f"Failed to fetch JWKS: {exc}") from exc


class Auth0Verifier:
    def __init__(
        self,
        domain: str,
        audience: str,
        issuer: str,
        required_scope: str = "",
        jwks_cache_seconds: int = 3600,
    ) -> None:
        self.audience = audience
        self.issuer = issuer
        self.required_scope = required_scope
        self.algorithms = ["RS256"]
        self.jwks_cache = JWKSCache(
            jwks_url=f"https://{domain}/.well-known/jwks.json",
            ttl_seconds=jwks_cache_seconds,
        )

    async def verify(self, token: str, http_client: httpx.AsyncClient) -> AuthenticatedUser:
        try:
            unverified_header = jwt.get_unverified_header(token)
        except JWTError as exc:
            raise AuthError(f"Invalid token header: {exc}") from exc

        kid = unverified_header.get("kid")
        if not kid:
            raise AuthError("Token missing 'kid' header.")

        jwks = await self.jwks_cache.get(http_client=http_client, force_refresh=False)
        key = next((k for k in jwks["keys"] if k.get("kid") == kid), None)

        # Force refresh once on kid miss to handle key rotation quickly.
        if key is None:
            jwks = await self.jwks_cache.get(http_client=http_client, force_refresh=True)
            key = next((k for k in jwks["keys"] if k.get("kid") == kid), None)
            if key is None:
                raise AuthError("Signing key not found for token.")

        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=self.algorithms,
                audience=self.audience,
                issuer=self.issuer,
            )
        except JWTError as exc:
            raise AuthError(f"Token validation failed: {exc}") from exc

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub:
            raise AuthError("Token missing 'sub' claim.")

        scope_claim = claims.get("scope") or ""
        scopes = set(scope_claim.split()) if isinstance(scope_claim, str) else set()

        permissions_claim = claims.get("permissions") or []
        if isinstance(permissions_claim, list):
            permissions = {str(p) for p in permissions_claim}
        elif isinstance(permissions_claim, str):
            permissions = set(permissions_claim.split())
        else:
            permissions = set()

        if self.required_scope:
            has_scope = self.required_scope in scopes or self.required_scope in permissions
            if not has_scope:
                raise AuthError(f"Missing required scope/permission: {self.required_scope}")

        return AuthenticatedUser(sub=sub, scopes=scopes, permissions=permissions, claims=claims)


class AuthMiddleware(BaseHTTPMiddleware):
    PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    def __init__(self, app: FastAPI, verifier: Optional[Auth0Verifier], auth_required: bool) -> None:
        super().__init__(app)
        self.verifier = verifier
        self.auth_required = auth_required

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" or request.url.path in self.PUBLIC_PATHS:
            return await call_next(request)

        if not self.auth_required:
            request.state.user = None
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing Bearer token."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        token = auth_header[len("Bearer "):].strip()
        if not token:
            return JSONResponse(
                status_code=401,
                content={"detail": "Empty Bearer token."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            verifier = self.verifier
            if verifier is None:
                raise AuthError("Auth verifier not configured.")
            user = await verifier.verify(token, http_client=request.app.state.http_client)
            request.state.user = user
        except AuthError as exc:
            detail = str(exc) if EXPOSE_AUTH_ERRORS else "Unauthorized"
            return JSONResponse(
                status_code=401,
                content={"detail": detail},
                headers={"WWW-Authenticate": "Bearer"},
            )

        return await call_next(request)


# ----------------------------
# Rate limiting
# ----------------------------

@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    remaining: int
    retry_after: int
    reset_epoch: int


class RateLimiter(Protocol):
    async def check(self, key: str, spec: RateSpec) -> RateDecision:
        ...


class MemoryRateLimiter:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._buckets: Dict[str, tuple[int, int]] = {}

    async def check(self, key: str, spec: RateSpec) -> RateDecision:
        now = int(time.time())
        reset_at = now + spec.window_seconds
        async with self._lock:
            count, existing_reset = self._buckets.get(key, (0, reset_at))
            if now >= existing_reset:
                count = 0
                existing_reset = now + spec.window_seconds
            count += 1
            self._buckets[key] = (count, existing_reset)

            allowed = count <= spec.limit
            remaining = max(0, spec.limit - count)
            retry_after = max(0, existing_reset - now) if not allowed else 0
            return RateDecision(
                allowed=allowed,
                remaining=remaining,
                retry_after=retry_after,
                reset_epoch=existing_reset,
            )


_REDIS_WINDOW_LUA = """
local key = KEYS[1]
local window = tonumber(ARGV[1])
local current = redis.call("INCR", key)
if current == 1 then
  redis.call("EXPIRE", key, window)
end
local ttl = redis.call("TTL", key)
if ttl < 0 then ttl = window end
return {current, ttl}
"""


class RedisRateLimiter:
    def __init__(self, redis_client: redis.Redis) -> None:
        self.redis = redis_client

    async def check(self, key: str, spec: RateSpec) -> RateDecision:
        now = int(time.time())
        current, ttl = await self.redis.eval(_REDIS_WINDOW_LUA, 1, key, spec.window_seconds)
        count = int(current)
        ttl_i = max(0, int(ttl))
        allowed = count <= spec.limit
        remaining = max(0, spec.limit - count)
        retry_after = ttl_i if not allowed else 0
        return RateDecision(
            allowed=allowed,
            remaining=remaining,
            retry_after=retry_after,
            reset_epoch=now + ttl_i,
        )


def client_identity(request: Request) -> str:
    user: Optional[AuthenticatedUser] = getattr(request.state, "user", None)
    if user:
        return f"user:{user.sub}"

    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            ip = forwarded.split(",")[0].strip()
            if ip:
                return f"ip:{ip}"

    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: FastAPI, enabled: bool = True) -> None:
        super().__init__(app)
        self.enabled = enabled

    async def dispatch(self, request: Request, call_next):
        if not self.enabled or request.method == "OPTIONS" or request.url.path in {"/health", "/docs", "/openapi.json", "/redoc"}:
            return await call_next(request)

        limiter: RateLimiter = request.app.state.rate_limiter

        identity = client_identity(request)
        route_key = f"rl:route:{request.url.path}:{identity}"
        global_key = f"rl:global:{identity}"

        try:
            route_spec = FEEDBACK_RATE if request.url.path == "/v1/shot-feedback" else GLOBAL_RATE
            route_decision = await limiter.check(route_key, route_spec)
            if not route_decision.allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded."},
                    headers={
                        "Retry-After": str(route_decision.retry_after),
                        "X-RateLimit-Limit": str(route_spec.limit),
                        "X-RateLimit-Remaining": str(route_decision.remaining),
                        "X-RateLimit-Reset": str(route_decision.reset_epoch),
                    },
                )

            global_decision = await limiter.check(global_key, GLOBAL_RATE)
            if not global_decision.allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Global rate limit exceeded."},
                    headers={
                        "Retry-After": str(global_decision.retry_after),
                        "X-RateLimit-Limit": str(GLOBAL_RATE.limit),
                        "X-RateLimit-Remaining": str(global_decision.remaining),
                        "X-RateLimit-Reset": str(global_decision.reset_epoch),
                    },
                )
        except Exception:
            if not RATE_LIMIT_FAIL_OPEN:
                return JSONResponse(status_code=503, content={"detail": "Rate limiter unavailable."})

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(route_spec.limit)
        response.headers["X-RateLimit-Remaining"] = str(route_decision.remaining)
        response.headers["X-RateLimit-Reset"] = str(route_decision.reset_epoch)
        return response


# ----------------------------
# Operational middleware
# ----------------------------

class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if APP_ENV == "production":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


class TimeoutMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: FastAPI, timeout_seconds: int) -> None:
        super().__init__(app)
        self.timeout_seconds = timeout_seconds

    async def dispatch(self, request: Request, call_next):
        try:
            return await asyncio.wait_for(call_next(request), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            request_id = getattr(request.state, "request_id", None)
            return JSONResponse(status_code=504, content={"detail": "Request timeout.", "request_id": request_id})


class ContentLengthLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: FastAPI, max_bytes: int) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        raw = request.headers.get("content-length")
        if raw:
            try:
                if int(raw) > self.max_bytes:
                    return JSONResponse(status_code=413, content={"detail": "Request body too large."})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
        return await call_next(request)


# ----------------------------
# API Models (match iOS payload)
# ----------------------------

class PointPayload(BaseModel):
    x: float
    y: float


class RectPayload(BaseModel):
    x: float
    y: float
    width: float
    height: float


class DetectionPayload(BaseModel):
    confidence: float = Field(ge=0, le=1)
    bbox: RectPayload


class ShotPayload(BaseModel):
    shotIndex: int = Field(ge=1)
    isMake: bool
    timestamp: datetime


class PoseFramePayload(BaseModel):
    timestamp: float
    bodyJoints: Dict[str, PointPayload] = Field(default_factory=dict)
    hands: List[Dict[str, PointPayload]] = Field(default_factory=list)


class DetectionFramePayload(BaseModel):
    timestamp: float
    ball: Optional[DetectionPayload] = None
    hoop: Optional[DetectionPayload] = None


class ShotFeedbackRequest(BaseModel):
    shot: ShotPayload
    poseWindow: List[PoseFramePayload] = Field(default_factory=list)
    detectionWindow: List[DetectionFramePayload] = Field(default_factory=list)

    @field_validator("poseWindow")
    @classmethod
    def validate_pose_window_size(cls, value: List[PoseFramePayload]) -> List[PoseFramePayload]:
        if len(value) > 300:
            raise ValueError("poseWindow too large (max 300 frames)")
        return value

    @field_validator("detectionWindow")
    @classmethod
    def validate_detection_window_size(cls, value: List[DetectionFramePayload]) -> List[DetectionFramePayload]:
        if len(value) > 300:
            raise ValueError("detectionWindow too large (max 300 frames)")
        return value


class ShotFeedbackResponse(BaseModel):
    feedback: str


# ----------------------------
# Helpers
# ----------------------------

def _downsample(items: List[Any], target: int) -> List[Any]:
    if len(items) <= target:
        return items
    step = max(1, len(items) // target)
    return items[::step][-target:]


def _compact_pose_window(frames: List[PoseFramePayload]) -> List[dict]:
    out: List[dict] = []
    for frame in _downsample(frames, 36):
        out.append(
            {
                "t": round(frame.timestamp, 3),
                "bodyJoints": {
                    k: [round(v.x, 4), round(v.y, 4)] for k, v in frame.bodyJoints.items()
                },
                "hands": [
                    {k: [round(v.x, 4), round(v.y, 4)] for k, v in hand.items()}
                    for hand in frame.hands
                ],
            }
        )
    return out


def _compact_detection_window(frames: List[DetectionFramePayload]) -> List[dict]:
    out: List[dict] = []
    for frame in _downsample(frames, 36):
        row: dict[str, Any] = {"t": round(frame.timestamp, 3), "ball": None, "hoop": None}
        if frame.ball:
            row["ball"] = {
                "c": round(frame.ball.confidence, 3),
                "b": [
                    round(frame.ball.bbox.x, 4),
                    round(frame.ball.bbox.y, 4),
                    round(frame.ball.bbox.width, 4),
                    round(frame.ball.bbox.height, 4),
                ],
            }
        if frame.hoop:
            row["hoop"] = {
                "c": round(frame.hoop.confidence, 3),
                "b": [
                    round(frame.hoop.bbox.x, 4),
                    round(frame.hoop.bbox.y, 4),
                    round(frame.hoop.bbox.width, 4),
                    round(frame.hoop.bbox.height, 4),
                ],
            }
        out.append(row)
    return out


def _extract_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    parts: List[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            value = getattr(content, "text", None)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
    return "\n".join(parts).strip()


def _is_retryable_openai_error(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    retryable_markers = [
        "timeout",
        "ratelimit",
        "rate limit",
        "apiconnection",
        "serviceunavailable",
        "internalserver",
        "temporar",
        "connection reset",
    ]
    return any(m in name or m in msg for m in retryable_markers)


async def _call_openai_with_retry(
    openai_client: AsyncOpenAI,
    model: str,
    input_payload: list[dict[str, Any]],
) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(OPENAI_MAX_RETRIES + 1):
        try:
            return await asyncio.wait_for(
                openai_client.responses.create(
                    model=model,
                    input=input_payload,
                    temperature=0.2,
                    max_output_tokens=220,
                ),
                timeout=OPENAI_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            last_exc = exc
            if attempt >= OPENAI_MAX_RETRIES or not _is_retryable_openai_error(exc):
                break
            backoff = (0.35 * (2**attempt)) + random.uniform(0.0, 0.2)
            await asyncio.sleep(backoff)

    assert last_exc is not None
    raise last_exc


# ----------------------------
# App
# ----------------------------

app = FastAPI(
    title="AIBallz Feedback API",
    version="2.0.0",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

app.add_middleware(RequestIDMiddleware)
app.add_middleware(ContentLengthLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(TimeoutMiddleware, timeout_seconds=REQUEST_TIMEOUT_SECONDS)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(GZipMiddleware, minimum_size=1024)

if "*" not in ALLOWED_HOSTS:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_credentials="*" not in ALLOW_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

auth_verifier: Optional[Auth0Verifier] = None
if AUTH_REQUIRED:
    auth_verifier = Auth0Verifier(
        domain=AUTH0_DOMAIN,
        audience=AUTH0_AUDIENCE,
        issuer=AUTH0_ISSUER,
        required_scope=AUTH0_REQUIRED_SCOPE,
        jwks_cache_seconds=JWKS_CACHE_SECONDS,
    )

# IMPORTANT: add RateLimit first, then Auth second (Auth runs first in Starlette chain).
app.add_middleware(RateLimitMiddleware, enabled=RATE_LIMIT_ENABLED)
app.add_middleware(AuthMiddleware, verifier=auth_verifier, auth_required=AUTH_REQUIRED)


@app.on_event("startup")
async def on_startup() -> None:
    app.state.http_client = httpx.AsyncClient(timeout=5.0)
    app.state.openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    app.state.openai_sem = asyncio.Semaphore(OPENAI_MAX_CONCURRENCY)

    if RATE_LIMIT_ENABLED and RATE_LIMIT_REDIS_URL:
        redis_client = redis.from_url(
            RATE_LIMIT_REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
            health_check_interval=30,
        )
        try:
            await redis_client.ping()
            app.state.redis_client = redis_client
            app.state.rate_limiter = RedisRateLimiter(redis_client)
        except Exception:
            if not RATE_LIMIT_FAIL_OPEN:
                raise
            app.state.redis_client = None
            app.state.rate_limiter = MemoryRateLimiter()
    else:
        app.state.redis_client = None
        app.state.rate_limiter = MemoryRateLimiter()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    http_client: httpx.AsyncClient = app.state.http_client
    await http_client.aclose()

    redis_client = getattr(app.state, "redis_client", None)
    if redis_client is not None:
        await redis_client.close()


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", None)
    if DEBUG:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}", "request_id": request_id},
        )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "request_id": request_id},
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/me")
async def me(request: Request) -> dict[str, Any]:
    user: Optional[AuthenticatedUser] = getattr(request.state, "user", None)
    if AUTH_REQUIRED and user is None:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if user is None:
        return {"authenticated": False}
    return {
        "authenticated": True,
        "sub": user.sub,
        "scopes": sorted(user.scopes),
        "permissions": sorted(user.permissions),
    }


@app.post("/v1/shot-feedback", response_model=ShotFeedbackResponse)
async def shot_feedback(payload: ShotFeedbackRequest, request: Request) -> ShotFeedbackResponse:
    user: Optional[AuthenticatedUser] = getattr(request.state, "user", None)
    if AUTH_REQUIRED and user is None:
        raise HTTPException(status_code=401, detail="Unauthorized")

    pose_context = _compact_pose_window(payload.poseWindow)
    detection_context = _compact_detection_window(payload.detectionWindow)

    llm_input = {
        "shot": {
            "shotIndex": payload.shot.shotIndex,
            "isMake": payload.shot.isMake,
            "timestamp": payload.shot.timestamp.isoformat(),
        },
        "poseWindow": pose_context,
        "detectionWindow": detection_context,
        "user": {"sub": user.sub} if user else None,
    }

    system_prompt = (
        "You are an expert basketball shooting coach. "
        "Use the time-series pose and ball/hoop detections to give concise, practical feedback. "
        "Focus on mechanics the athlete can fix immediately. "
        "Return plain text with exactly 4 short lines:\n"
        "Verdict: ...\n"
        "Strength: ...\n"
        "Fix: ...\n"
        "Drill: ..."
    )

    user_prompt = (
        "Analyze this shot context JSON and give form feedback.\n"
        f"{json.dumps(llm_input, separators=(',', ':'), ensure_ascii=True)}"
    )

    try:
        async with request.app.state.openai_sem:
            response = await _call_openai_with_retry(
                openai_client=request.app.state.openai_client,
                model=OPENAI_MODEL,
                input_payload=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {exc}") from exc

    feedback = _extract_text(response)
    if not feedback:
        raise HTTPException(status_code=502, detail="OpenAI returned empty feedback.")

    return ShotFeedbackResponse(feedback=feedback)
