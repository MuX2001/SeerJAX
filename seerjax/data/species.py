"""Species metadata for the playable pool frozen at OpenSeer 9417bbca.

Gender uses roster.json values. King membership follows king_def in fx_b4.cpp,
checking effect 760 in the default and awakened kits, independent of the moves
chosen for this specific build.
"""

MALE = frozenset(
    (
        3291,
        3407,
        3414,
        3425,
        3432,
        3541,
        3637,
        3739,
        3741,
        3886,
        4004,
        4125,
        4126,
        4163,
        4258,
        4354,
        4355,
        4358,
        4421,
        4444,
        4468,
        4644,
        4648,
        4661,
        4750,
        4766,
        4921,
        4930,
        4946,
        4947,
        4951,
        4995,
    )
)
FEMALE = frozenset(
    (
        3507,
        3613,
        3673,
        3711,
        3740,
        4364,
        4372,
        4510,
        4622,
        4633,
        4643,
        4697,
        4712,
        4732,
        4840,
        4853,
        4872,
        4903,
        4911,
        4942,
    )
)
KINGS = frozenset((3407, 3432, 3613, 3711, 3740, 3886, 4004, 4125, 4946, 4947))


def gender(species):
    return 1 if species in MALE else 2 if species in FEMALE else 0
