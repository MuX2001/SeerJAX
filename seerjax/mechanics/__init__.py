"""Shared battle mechanics, independent of team selection and format."""

from .. import rules


def registrations():
    """Return hook installers in their execution order without loading any teams."""
    from . import blessings, equipment, lyrics, marks, passives, potion_souls, skills, souls

    return (
        potion_souls.register,
        equipment.register,
        souls.register,
        marks.register,
        skills.register,
        passives.register,
        lyrics.register,
        blessings.register,
    )


def compile_pvp(
    *,
    pool,
    builds,
    data,
    reserve,
    inputs,
    items=None,
    item_count=None,
    pots=None,
    extra_rules=(),
    engine=rules.NATIVE,
):
    """Bind the same mechanics and type chart for fixed and sampled parties."""
    from ..engine import compile_scenario
    from .elements import type_matchups
    from .souls import standby_recovery

    builds = tuple(builds)
    if engine.openseer_extras and any(f.soul == 2059 for f in builds):
        data = {**data, "extra_elements": (*data.get("extra_elements", ()), 12, 222)}
    elements, relations = type_matchups(data)
    standby = standby_recovery(reserve)
    if engine.openseer_extras:
        # OpenSeer has no off-roster bag in this mode. Soul 306 checks the
        # combat roster itself, never the optional standby list.
        standby = (0, 0)
    return compile_scenario(
        pool=pool,
        engine=engine,
        builds=builds,
        moves=data["moves"],
        elements=elements,
        relations=relations,
        reserve=standby,
        registrations=(*registrations(), *extra_rules),
        items=items,
        item_count=item_count,
        pots=pots,
        inputs=inputs,
    )
