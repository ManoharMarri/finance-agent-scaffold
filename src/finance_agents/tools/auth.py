"""Tool authentication and authorization system."""

from dataclasses import dataclass
from enum import Enum
from functools import wraps
from typing import Any, Callable, Protocol

from finance_agents.config.settings import get_settings
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)


class AuthMethod(Enum):
    API_KEY = "api_key"
    OAUTH2 = "oauth2"
    BEARER = "bearer"
    NONE = "none"


@dataclass
class AuthContext:
    """Authentication context for tool execution."""

    method: AuthMethod
    credentials: dict[str, Any]
    user_id: str | None = None
    permissions: list[str] | None = None


class AuthProvider(Protocol):
    """Protocol for authentication providers."""

    async def authenticate(self, context: AuthContext) -> bool: ...
    async def refresh(self, context: AuthContext) -> AuthContext: ...


class ApiKeyAuthProvider:
    """API Key authentication provider."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._keys: dict[str, str] = {}

    def register_key(self, service: str, key: str) -> None:
        """Register an API key for a service."""
        self._keys[service] = key

    async def authenticate(self, context: AuthContext) -> bool:
        if context.method != AuthMethod.API_KEY:
            return False
        service = context.credentials.get("service")
        key = context.credentials.get("key")
        return service in self._keys and self._keys[service] == key

    async def refresh(self, context: AuthContext) -> AuthContext:
        return context


class ToolAuthenticator:
    """Centralized tool authentication manager."""

    def __init__(self) -> None:
        self.providers: dict[AuthMethod, AuthProvider] = {
            AuthMethod.API_KEY: ApiKeyAuthProvider(),
        }
        self._load_default_keys()

    def _load_default_keys(self) -> None:
        """Load API keys from settings."""
        settings = get_settings()
        provider = self.providers[AuthMethod.API_KEY]
        if isinstance(provider, ApiKeyAuthProvider):
            if settings.bloomberg_api_key:
                provider.register_key("bloomberg", settings.bloomberg_api_key.get_secret_value())
            if settings.alpha_vantage_api_key:
                provider.register_key(
                    "alpha_vantage", settings.alpha_vantage_api_key.get_secret_value()
                )
            if settings.trading_api_key:
                provider.register_key("trading", settings.trading_api_key.get_secret_value())

    async def authorize(
        self,
        tool_name: str,
        context: AuthContext,
    ) -> bool:
        """Check if tool execution is authorized."""
        provider = self.providers.get(context.method)
        if not provider:
            logger.warning("unknown_auth_method", method=context.method)
            return False

        authenticated = await provider.authenticate(context)
        if not authenticated:
            logger.warning("auth_failed", tool=tool_name, user=context.user_id)
            return False

        required_perms = self._get_required_permissions(tool_name)
        if required_perms and context.permissions:
            if not all(p in context.permissions for p in required_perms):
                logger.warning("permission_denied", tool=tool_name, user=context.user_id)
                return False

        logger.info("auth_success", tool=tool_name, user=context.user_id)
        return True

    def _get_required_permissions(self, tool_name: str) -> list[str]:
        """Get required permissions for a tool."""
        permission_map = {
            "execute_trade": ["trading:execute"],
            "get_portfolio": ["portfolio:read"],
            "calculate_var": ["risk:read"],
        }
        return permission_map.get(tool_name, [])


authenticator = ToolAuthenticator()


def require_auth(
    method: AuthMethod = AuthMethod.API_KEY,
    service: str | None = None,
    permissions: list[str] | None = None,
) -> Callable:
    """Decorator to enforce authentication on tool functions."""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            settings = get_settings()
            credentials = {"service": service or func.__name__}

            if method == AuthMethod.API_KEY:
                if service == "alpha_vantage" and settings.alpha_vantage_api_key:
                    credentials["key"] = settings.alpha_vantage_api_key.get_secret_value()
                elif service == "bloomberg" and settings.bloomberg_api_key:
                    credentials["key"] = settings.bloomberg_api_key.get_secret_value()

            context = AuthContext(
                method=method,
                credentials=credentials,
                permissions=permissions,
            )

            authorized = await authenticator.authorize(func.__name__, context)
            if not authorized:
                raise PermissionError(f"Authentication failed for tool: {func.__name__}")

            return await func(*args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        import inspect
        if inspect.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
