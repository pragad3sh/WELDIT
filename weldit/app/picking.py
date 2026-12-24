"""Small VTK prop-to-instance mapping used by hover and click selection."""
from __future__ import annotations


def prop_key(prop) -> str | None:
    if prop is None:
        return None
    address = getattr(prop, "GetAddressAsString", None)
    return address("") if address is not None else str(id(prop))


class InstanceActorRegistry:
    """Map pickable VTK props to stable Scene instance ids."""

    def __init__(self):
        self._instance_by_prop: dict[str, str] = {}

    def register(self, prop, instance_id: str) -> None:
        key = prop_key(prop)
        if key is None:
            raise ValueError("cannot register a null VTK prop")
        self._instance_by_prop[key] = str(instance_id)

    def unregister(self, prop) -> None:
        key = prop_key(prop)
        if key is not None:
            self._instance_by_prop.pop(key, None)

    def resolve(self, prop) -> str | None:
        key = prop_key(prop)
        return self._instance_by_prop.get(key) if key is not None else None
