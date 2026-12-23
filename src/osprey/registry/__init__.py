"""Registry system for Osprey components.

Re-exports registration dataclasses, the configuration provider interface,
and the global registry singleton.

.. seealso:: :doc:`/developer-guides/registry-system`
"""

# Core registry system
# Framework components for application use - all shared definitions in base
from .base import (
    ArielEnhancementModuleRegistration,
    ArielIngestionAdapterRegistration,
    ArielSearchModuleRegistration,
    ConnectorRegistration,
    ExtendedRegistryConfig,
    ProviderRegistration,
    RegistryConfig,
    RegistryConfigProvider,
    ServiceRegistration,
)

# Helper functions for simplified registry creation
from .helpers import extend_framework_registry
from .manager import (
    RegistryManager,
    get_registry,
    initialize_registry,
    register_registry_connectors,
    reset_registry,
)

__all__ = [
    # Core registry system
    "RegistryManager",
    "get_registry",
    "initialize_registry",
    "register_registry_connectors",
    "reset_registry",
    # Configuration classes for applications
    "RegistryConfigProvider",
    "ServiceRegistration",
    "ProviderRegistration",
    "ConnectorRegistration",
    "RegistryConfig",
    "ExtendedRegistryConfig",
    # ARIEL module registration types
    "ArielSearchModuleRegistration",
    "ArielEnhancementModuleRegistration",
    "ArielIngestionAdapterRegistration",
    # Helper functions
    "extend_framework_registry",
]
