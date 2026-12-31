from atom.config import Config, resolve_block_drafter_profile
from atom.spec_decode.drafter import Drafter
from atom.spec_decode.eagle_proposer import EagleProposer
from atom.utils import resolve_obj_by_qualname


def build_drafter(config: Config, device, runner) -> Drafter:
    """Construct the speculative drafter for this config.

    Block-parallel DSpark vs serial EAGLE/MTP is the only flavor branch; every
    downstream call-site depends on the ``Drafter`` contract, not the concrete
    type.
    """
    return drafter_class(config)(config, device, runner)


def drafter_class(config: Config) -> type[Drafter]:
    """The drafter class this config speculates with, on every PP stage."""
    spec = config.speculative_config
    profile = resolve_block_drafter_profile(spec)
    if profile is not None:
        return resolve_obj_by_qualname(profile.proposer_class)
    return EagleProposer
