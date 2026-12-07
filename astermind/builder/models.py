"""Compatibility imports for physical resource configuration."""
from typing import Annotated, Literal
from pydantic import BeforeValidator, Field
from astermind.builder.config.platform import (
    Platform, read_platform, ComputeSatellite, CommunicationSatellite, RemoteSensingSatellite,
)
from astermind.common.contracts import Contract, Identifier, Nanoseconds, Bandwidth
from astermind.builder.config.resources import (
    Cell,
    Satellite,
    Device,
    NetworkEndpoint,
    AvailabilityWindow,
    OSReferenceLayout,
    LinkPolicyConfig,
    Link,
    Template,
    Scenario,
)

__all__ = ['Cell', 'Satellite', 'Device', 'AvailabilityWindow', 'OSReferenceLayout', 'LinkPolicyConfig', 'Link', 'Template', 'Scenario']
__all__ += ['NetworkEndpoint', 'ComputeSatellite', 'CommunicationSatellite', 'RemoteSensingSatellite']
