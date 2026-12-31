"""Generic plugin registry and lightweight dependency injection container."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import inspect
import threading
from typing import Any, Callable, Dict, Generic, Iterator, List, Optional, Set, Tuple, Type, TypeVar

T = TypeVar("T")


class RegistryError(Exception):
    """Base error for plugin registry and DI container failures."""


class DuplicateRegistrationError(RegistryError):
    """Raised when registering a name or service type that already exists."""


class ResolutionError(RegistryError):
    """Raised when a requested plugin or service cannot be resolved."""


class CircularDependencyError(ResolutionError):
    """Raised when dependency resolution encounters a cycle."""


@dataclass(frozen=True)
class PluginMetadata:
    """Descriptive metadata attached to a registered plugin."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    tags: Tuple[str, ...] = ()
    priority: int = 0
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _PluginEntry(Generic[T]):
    metadata: PluginMetadata
    item: T


class PluginRegistry(Generic[T]):
    """Thread-safe named plugin registry with tag filtering and priority sorting."""

    def __init__(self, namespace: str) -> None:
        self._namespace = namespace
        self._lock = threading.RLock()
        self._entries: Dict[str, _PluginEntry[T]] = {}

    @property
    def namespace(self) -> str:
        return self._namespace

    def register(
        self,
        name: str,
        item: T,
        *,
        version: str = "1.0.0",
        description: str = "",
        tags: Optional[List[str]] = None,
        priority: int = 0,
        override: bool = False,
        extras: Optional[Dict[str, Any]] = None,
    ) -> T:
        """Register a plugin instance or callable under ``name``."""
        key = name.strip().lower()
        if not key:
            raise ValueError("Plugin name must not be empty")
        meta = PluginMetadata(
            name=key,
            version=version,
            description=description,
            tags=tuple(sorted(set(tags or ()))),
            priority=priority,
            extras=dict(extras or {}),
        )
        with self._lock:
            if key in self._entries and not override:
                raise DuplicateRegistrationError(f"{self._namespace}: plugin {key!r} is already registered")
            self._entries[key] = _PluginEntry(metadata=meta, item=item)
        return item

    def plugin(
        self,
        name: str,
        *,
        version: str = "1.0.0",
        description: str = "",
        tags: Optional[List[str]] = None,
        priority: int = 0,
        override: bool = False,
    ) -> Callable[[T], T]:
        """Decorator shorthand for registering a class or factory function."""

        def decorator(target: T) -> T:
            return self.register(
                name,
                target,
                version=version,
                description=description,
                tags=tags,
                priority=priority,
                override=override,
            )

        return decorator

    def get(self, name: str) -> T:
        """Return the plugin registered under ``name`` or raise ``ResolutionError``."""
        key = name.strip().lower()
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            raise ResolutionError(f"{self._namespace}: unknown plugin {key!r}")
        return entry.item

    def metadata(self, name: str) -> PluginMetadata:
        """Return metadata for the named plugin."""
        key = name.strip().lower()
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            raise ResolutionError(f"{self._namespace}: unknown plugin {key!r}")
        return entry.metadata

    def list_plugins(self, tag: Optional[str] = None) -> List[PluginMetadata]:
        """Return plugin metadata ordered by descending priority then name."""
        with self._lock:
            metas = [entry.metadata for entry in self._entries.values()]
        if tag is not None:
            metas = [m for m in metas if tag in m.tags]
        return sorted(metas, key=lambda m: (-m.priority, m.name))

    def unregister(self, name: str) -> bool:
        """Remove a plugin by name, returning True if it existed."""
        key = name.strip().lower()
        with self._lock:
            return self._entries.pop(key, None) is not None


class ServiceLifetime(str, Enum):
    """Lifecycle policy for services managed by ``ServiceContainer``."""

    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


@dataclass
class _ServiceDescriptor:
    factory: Callable[["ServiceContainer"], Any]
    lifetime: ServiceLifetime
    instance: Any = None
    has_instance: bool = False


class ServiceContainer:
    """Minimal DI container supporting singletons, transients, and scopes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._descriptors: Dict[Any, _ServiceDescriptor] = {}
        self._disposers: List[Callable[[], None]] = []
        self._local = threading.local()

    def register_instance(self, token: Any, instance: Any) -> None:
        """Bind a pre-constructed singleton instance to ``token``."""
        with self._lock:
            self._descriptors[token] = _ServiceDescriptor(
                factory=lambda _c: instance,
                lifetime=ServiceLifetime.SINGLETON,
                instance=instance,
                has_instance=True,
            )

    def register_factory(
        self,
        token: Any,
        factory: Callable[["ServiceContainer"], Any],
        lifetime: ServiceLifetime = ServiceLifetime.SINGLETON,
    ) -> None:
        """Register a factory callable invoked with this container."""
        with self._lock:
            self._descriptors[token] = _ServiceDescriptor(factory=factory, lifetime=lifetime)

    def register_type(
        self,
        token: Any,
        impl: Type[Any],
        lifetime: ServiceLifetime = ServiceLifetime.SINGLETON,
    ) -> None:
        """Register a class whose annotated constructor parameters are auto-resolved."""
        sig = inspect.signature(impl.__init__)

        def builder(container: ServiceContainer) -> Any:
            kwargs: Dict[str, Any] = {}
            for pname, param in sig.parameters.items():
                if pname == "self":
                    continue
                if param.annotation is not inspect.Parameter.empty and container.has(param.annotation):
                    kwargs[pname] = container.resolve(param.annotation)
                elif param.default is inspect.Parameter.empty:
                    raise ResolutionError(f"Cannot auto-resolve parameter {pname!r} for {impl.__name__}")
            return impl(**kwargs)

        self.register_factory(token, builder, lifetime=lifetime)

    def has(self, token: Any) -> bool:
        """Return True if ``token`` is registered."""
        with self._lock:
            return token in self._descriptors

    def resolve(self, token: Any) -> Any:
        """Resolve a registered dependency while guarding against cycles."""
        stack: List[Any] = getattr(self._local, "resolving", [])
        if token in stack:
            cycle = " -> ".join(repr(item) for item in (*stack, token))
            raise CircularDependencyError(f"Circular dependency detected: {cycle}")
        with self._lock:
            descriptor = self._descriptors.get(token)
        if descriptor is None:
            raise ResolutionError(f"No service registered for {token!r}")
        if descriptor.lifetime is ServiceLifetime.SINGLETON and descriptor.has_instance:
            return descriptor.instance
        scope_cache: Optional[Dict[Any, Any]] = getattr(self._local, "scope", None)
        if descriptor.lifetime is ServiceLifetime.SCOPED and scope_cache is not None and token in scope_cache:
            return scope_cache[token]

        next_stack = [*stack, token]
        self._local.resolving = next_stack
        try:
            instance = descriptor.factory(self)
        finally:
            self._local.resolving = stack

        if descriptor.lifetime is ServiceLifetime.SINGLETON:
            with self._lock:
                if not descriptor.has_instance:
                    descriptor.instance = instance
                    descriptor.has_instance = True
                return descriptor.instance
        if descriptor.lifetime is ServiceLifetime.SCOPED and scope_cache is not None:
            scope_cache[token] = instance
        return instance

    @contextmanager
    def scope(self) -> Iterator["ServiceContainer"]:
        """Enter a thread-local scope for ``ServiceLifetime.SCOPED`` services."""
        previous = getattr(self._local, "scope", None)
        self._local.scope = {}
        try:
            yield self
        finally:
            self._local.scope = previous
