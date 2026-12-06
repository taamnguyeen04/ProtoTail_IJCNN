"""Branch-specific modules are imported only if explicitly selected."""


def build_method(variant):
    if variant == "legacy_full":
        from .legacy.methods.prototail import ProtoTailPlugin
        return ProtoTailPlugin()
    if variant == "idea1_reliability":
        from .reliability_plugin import ReliabilityPlugin
        return ReliabilityPlugin()
    if variant == "idea2_matching":
        from .matching_plugin import MatchingPlugin
        return MatchingPlugin()
    raise ValueError(f"Unknown ProtoTail variant: {variant}")
