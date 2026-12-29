"""Single-lane, two-seat transition. The scheduler has no team-specific branches."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import rules
from ..hardware import cuda_device
from . import bp, open_math, potions
from .actions import HEAL, OPEN_SWITCH, PASS, RESTORE, SWITCH, is_switch
from .context import Context, choose, foe, stage_ratio, staged
from .program import Phase
from .state import State, Transition, View, active_rows, replace_active


def base_fields(book):
    book.fields(
        "guard",
        "barrier",
        "bonus_hp",
        "age",
        "charges",
        "block_once",
        "next_priority",
        "block_next",
        "revive",
        "endure",
        "next_amp",
        "next_crit",
        "next_dodge",
        "invulnerable",
        "resist_extra",
        "pp_inverted",
        "incoming_half",
        "damage_cap",
        "force_first",
        "crit_immune",
        "sure_hit",
    )
    book.fields(
        "immune",
        "reflect",
        "immune_down",
        "block_attack",
        "block_status",
        "no_heal",
        "less_heal",
        "crit",
        "priority",
        "extra_amp",
        "turn_heal",
        "dodge",
        "turn_fixed",
        "heal_hurt",
        "ignore_stages",
        "skill_lock",
        timed=True,
    )
    book.fields("resist_pct", "bonus_pct", "resist_bonus", "turn_charge")
    book.fields(
        "guard_percent",
        "guard_extra",
        "heal_block",
        "turn_pink",
        "protected_turns",
        "immune_extra",
        "clamp_red",
        "immune_large",
        "stagger",
        timed=True,
    )
    book.fields("entries", persistent=True)
    book.public.update(("guard", "barrier", "bonus_hp", "age"))
    book.fields("next_status", "next_guard", team=True)


class Plan(NamedTuple):
    slots: jax.Array
    eligible: jax.Array
    priority: jax.Array
    execute_first: jax.Array
    first: jax.Array
    moves: jax.Array
    actions: jax.Array
    free_pp: jax.Array


def _enter(s, entered, voluntary):
    c = Context(s)
    c.entered = entered
    c.voluntary = voluntary
    c.set("entries", entered, c.get("entries") + 1)
    c.set("age", entered, 0)
    c.set("block_once", entered, c.get("next_guard"))
    c.set("next_guard", entered, 0)
    c.afflict(foe(entered & (c.get("next_status") > 0)), foe(c.get("next_status")))
    c.set("next_status", entered, 0)
    s.scenario.book.emit(Phase.ENTER, c)
    return c.finish()


def start(seed, scenario, team=None):
    cuda_device()
    draft = None
    drafting = scenario.pool.draft and team is None
    if scenario.pool.draft:
        draft = bp.start(scenario.pool) if drafting else bp.empty(scenario.pool)
        if drafting:
            team = jnp.full((2, scenario.size), -1, jnp.int32)
    if team is None:
        team = scenario.pool.sample(seed)
    if team.shape != (2, scenario.size):
        raise ValueError("Expected an explicit combat lineup matching the scenario size")
    z = jnp.zeros(2, jnp.int32)
    book = scenario.book
    rng = rules.open_seed(seed) if book.openseer_extras else seed
    inventory = None
    if scenario.full:
        rng = jnp.stack((jnp.uint32(0), jnp.uint32(seed)))
        inventory = jnp.zeros((2, 11), jnp.int32)
    elif book.openseer:
        rng, inventory = potions.stock(rng, scenario)
    s = State(
        scenario,
        rng,
        jnp.int32(0),
        (seed & 1).astype(jnp.int32),
        team,
        jnp.zeros((*team.shape, 6), jnp.int32),
        jnp.zeros_like(team),
        jnp.zeros((*team.shape, 5), jnp.int32),
        z,
        jnp.zeros_like(team, dtype=bool),
        z > 0,
        jnp.bool_(False),
        jnp.int32(0),
        jnp.zeros((2, 6), jnp.int32),
        jnp.zeros((2, len(book.slots)), jnp.int32),
        jnp.zeros((2, 48), jnp.int32),
        jnp.zeros((*team.shape, len(book.persistent)), jnp.int32),
        jnp.zeros_like(team, dtype=bool),
        jnp.zeros((2, 3), jnp.int32),
        inventory,
        draft,
        jnp.zeros(scenario.program.words, jnp.uint32) if scenario.full else None,
    )
    if scenario.full and not drafting:
        from ..full.battle import begin

        return begin(s)
    return s if drafting else _begin(s, team)


def _begin(s, team):
    """Run opening hooks exactly once, after both private lineups are locked."""
    rows = s.scenario.build(team)
    stats = rows[:, :, 7:13]
    pp = s.scenario.move(rows[:, :, 13:])[..., 5]
    s = s._replace(
        team=team,
        stats=stats,
        hp=stats[..., 0],
        pp=jnp.where((team >= 0)[..., None], pp, 0),
        seen=jnp.broadcast_to(jnp.arange(s.scenario.size) == 0, team.shape),
    )
    c = Context(s)
    s.scenario.book.emit(Phase.OPEN, c)
    # Opening hooks may transform the entire party, including the bench.
    result = c.finish()
    return _enter(result, ~c.off, c.off)


def _begin_draft(s):
    team, count = bp.result(s.draft)
    present = jnp.arange(bp.TEAM) < count[:, None]
    return _begin(s, jnp.where(present, team, -1))


def legal_mask(s):
    cuda_device()
    if s.scenario.full:
        from ..full.battle import legal_mask as full_mask

        return full_mask(s)
    pp = active_rows(s.pp, s.active)
    c = Context(s)
    c.available = pp > 0
    c.can_swap = ~c.off
    s.scenario.book.emit(Phase.MASK, c)
    skill = c.available & (c.kit[:, :, 9] > 0)
    replacing = s.pending.any()
    decision = ~s.done & (~replacing | s.pending)
    other = s.active[:, None] != jnp.arange(s.scenario.size)
    swap = decision & (s.pending | ((s.effect("skill_lock") == 0) & c.can_swap))
    targets = other & (s.hp > 0) & swap[:, None]
    if s.scenario.book.openseer:
        targets = jnp.pad(targets, ((0, 0), (0, PASS - OPEN_SWITCH - s.scenario.size)))
        wait = jnp.where(replacing, ~s.pending, ~skill.any(-1))
        mask = ~s.done & jnp.concatenate(
            (skill & ~replacing, targets, wait[:, None], potions.mask(c) & ~replacing), -1
        )
        if s.draft is not None:
            draft = bp.mask(s.draft, s.scenario.pool)
            mask = jnp.pad(mask, ((0, 0), (0, draft.shape[-1] - mask.shape[-1])))
            mask = jnp.where(s.drafting, draft, mask)
        return mask
    items = jnp.broadcast_to(jnp.asarray(s.scenario.items) > 0, (2, 2))
    normal = jnp.concatenate((skill, items), -1)
    turn = jnp.where(
        s.done | replacing, (~s.pending[:, None]) & (jnp.arange(SWITCH) == HEAL), normal
    )
    return jnp.concatenate((turn, targets), -1)


def decision_needed(s, mask):
    need = ~s.done & (~s.pending.any() | s.pending)
    if s.draft is not None:
        # A stopped or exhausted seat can only wait for its opponent.
        need = jnp.where(s.drafting, mask[:, :-1].any(-1), need)
    return need


def observe(s):
    """Public information and each player's own builds. Private bench state is never projected."""
    data = s.scenario
    rows = s.rows
    cap = s.stats[:, :, 0]
    active = jnp.arange(data.size) == s.active[:, None]
    cap = cap + active * s.effect("bonus_hp")[:, None]
    public = jnp.stack(
        (
            active,
            s.hp > 0,
            s.hp / jnp.maximum(1, cap),
            cap / 2000,
            rows[:, :, 0] / 5000,
            rows[:, :, 1] / 2500,
        ),
        -1,
    )
    shown = jnp.where(s.seen[:, :, None], public, 0)
    own = jnp.concatenate((public, s.stats / 2000, s.pp / 40), -1)
    own = jnp.where(s.present[..., None], own, 0)
    kit = data.move(active_rows(rows, s.active)[:, 13:])
    move_features = jnp.stack(
        (
            kit[:, :, 0] / 40000,
            kit[:, :, 2] / 4,
            kit[:, :, 3] / 200,
            kit[:, :, 4] / 5,
            active_rows(s.pp, s.active) / jnp.maximum(1, kit[:, :, 5]),
        ),
        -1,
    )
    visible = [data.book.slots[k] for k in sorted(data.book.public)]
    scene = jnp.concatenate(
        (
            s.stages / 6,
            jnp.minimum(1, s.status / 4),
            s.effects[:, jnp.array(visible, dtype=jnp.int32)] / 10,
            s.last / jnp.array([40000, 5, 1500]),
        ),
        axis=-1,
    )
    enemy = foe(scene)
    if data.full:
        enemy = enemy.at[:, -3].set(data.public_moves(foe(s.last[:, 0])) / 40000)
    features = jnp.concatenate(
        (
            jnp.stack(
                (jnp.full(2, s.round / data.round_limit), s.challenger == jnp.arange(2), s.pending),
                -1,
            ),
            own.reshape(2, -1),
            foe(shown).reshape(2, -1),
            move_features.reshape(2, -1),
            scene,
            enemy,
            jnp.tanh(s.effects / 10),
        ),
        axis=-1,
    )
    mask = legal_mask(s)
    if data.book.openseer:
        features = jnp.concatenate((features, potions.observe(s)), axis=-1)
    if s.draft is not None:
        features = bp.add_scene(s, features, options=bp.compact_options(s, mask))
    return View(features, mask, decision_needed(s, mask))


def _switch(s, actions, fighting):
    book = s.scenario.book
    swap = is_switch(s.scenario, actions)
    active = jnp.where(swap, actions - s.scenario.switch_start, s.active)
    c = Context(s)
    c.leaving = swap
    c.voluntary = swap & fighting
    book.emit(Phase.LEAVE, c)
    c.hp = jnp.where(swap, jnp.minimum(c.hp, c.base), c.hp)
    s = c.finish()
    saved = jnp.array([book.slots[k] for k in sorted(book.persistent)], jnp.int32)
    keep = jnp.array([k in book.team for k in book.slots])
    memory = replace_active(s.memory, s.active, s.effects[:, saved])
    incoming = jnp.where(keep, s.effects, 0).at[:, saved].set(active_rows(memory, active))
    s = s._replace(
        active=active,
        seen=s.seen | (active[:, None] == jnp.arange(s.scenario.size)),
        stages=choose(swap, 0, s.stages),
        status=choose(swap, 0, s.status),
        effects=choose(swap, incoming, s.effects),
        memory=memory,
    )
    return _enter(s, swap, swap & fighting)


def _plan(s, actions):
    c = Context(s)
    book = s.scenario.book
    c.actions = actions
    if book.openseer:
        # Items target the active fighter after switches and before initiative.
        potions.apply(c, actions)
    c.slot = jnp.minimum(actions, 4)
    c.skill = actions < 5
    c.voluntary = is_switch(s.scenario, actions)
    c.free_pp = c.off
    c.move = active_rows(c.kit, c.slot)[:, 0]
    book.emit(Phase.SELECT, c)
    row = active_rows(c.kit, c.slot)
    c.move = jnp.where(c.skill, row[:, 0], 0)
    c.attack = c.skill & (row[:, 2] != 4)
    c.priority = row[:, 4] + c.get("next_priority") + 2 * (c.get("priority") > 0)
    c.speed = staged(c.stats[:, 5], c.stage[:, 4])
    c.set("next_priority", ~c.off, 0)
    c.set("resist_extra", ~c.off, 0)
    c.set("force_first", ~c.off, 0)
    c.set("age", ~c.off, c.get("age") + 1)
    book.emit(Phase.START, c)
    book.emit(Phase.PRIORITY, c)
    if book.openseer_extras:
        from ..mechanics import open_status

        rng, word = book.draw(c.rng)
        c.priority = jnp.where(c.skill.all(), jnp.clip(open_status.priority(c), -128, 127), 0)
        execute_first, tie = open_math.initiative(
            c.skill, c.priority, c.speed, c.get("force_first"), s.challenger, rules.bounded(word, 2)
        )
        c.rng = jnp.where(tie, rng, c.rng)
    else:
        rank = c.priority * 65536 + c.speed + (c.get("force_first") > 0) * 10000000
        tie = (rank[0] == rank[1]) & c.skill.all()
        rng, word = rules.draw(c.rng)
        c.rng = jnp.where(tie, rng, c.rng)
        second = jnp.where(tie, word < jnp.uint32(1 << 31), rank[1] > rank[0])
        # An item or a switch resolves before the opponent's move, but does not
        # take the first skill action. A redirected automatic move does participate.
        execute_first = jnp.where(
            c.skill.all(),
            second.astype(jnp.int32),
            jnp.where(c.skill.any(), c.skill[0].astype(jnp.int32), s.challenger),
        )
    first = c.skill & (~foe(c.skill) | (jnp.arange(2) == execute_first))
    plan = Plan(c.slot, c.skill, c.priority, execute_first, first, row, actions, c.free_pp)
    return c.finish(), plan


def _action(plan, carry, side):
    s, history = carry
    c = Context(s)
    book = s.scenario.book
    c.first = plan.first
    c.last = plan.eligible & foe(c.first & (history[:, 0] != 0))
    c.history = history
    c.acting = (jnp.arange(2) == side) & (c.hp > 0).all()
    c.slot = plan.slots
    c.priority = plan.priority
    c.move, c.kind, c.category, c.power, _, _, accuracy, must_hit, crit_rate, _ = plan.moves.T
    c.max_pp = active_rows(c.maximum, c.slot)
    c.inverted = c.get("pp_inverted") > 0
    c.selected = plan.eligible
    c.muted = c.off
    c.move = jnp.where(c.selected, c.move, 0)
    c.switched = is_switch(s.scenario, plan.actions)
    c.free_pp = plan.free_pp
    c.attack = c.category != 4
    if not book.openseer:
        c.heal(c.acting & ~plan.eligible & (plan.actions == HEAL), c.rules.items[0])
        c.restore(c.acting & ~plan.eligible & (plan.actions == RESTORE), c.rules.items[1])

    if book.openseer_extras:
        from ..mechanics import open_status

        open_status.before_action(c)
        book.emit(Phase.PHASE, c)
        open_status.refill(c)
    c.pp_before = active_rows(c.pp, c.slot)
    if book.openseer_extras:
        # A legal submission survives PP drain by a faster opponent.
        c.used = c.acting & plan.eligible & (c.hp > 0)
        c.aim = open_math.accuracy(accuracy, c.stage[:, 5])
    else:
        c.used = c.acting & plan.eligible & ((c.pp_before > 0) | c.inverted | c.free_pp)
        c.aim = staged(accuracy, c.stage[:, 5])
    book.emit(Phase.READY, c)
    c.blocked = jnp.where(c.attack, c.get("block_attack"), c.get("block_status")) > 0
    c.blocked |= c.get("block_next") > 0
    c.set("block_next", c.used, 0)
    c.blocked |= plan.moves[:, 9] == 0
    c.hit = c.used & ~c.blocked
    c.trait_cut = c.zero
    c.trait_amp = c.zero
    c.generic_amp = c.zero
    c.amp = jnp.where(c.get("extra_amp") > 0, 100, 0) + c.get("next_amp")
    c.cut = c.zero
    c.extra = c.zero + 100
    c.reduce = c.zero
    c.halve_reduction = c.off
    c.count = c.zero + 1
    c.pierce = c.off
    c.bypass = c.off
    c.ignore = c.get("ignore_stages") > 0
    c.guaranteed = (c.get("crit") > 0) | (c.get("next_crit") > 0)
    c.critical_immune = c.get("crit_immune") > 0
    c.no_weak = c.off
    c.instakill = c.off
    c.max_damage = c.get("damage_cap")
    c.sure = (must_hit > 0) | (c.get("sure_hit") > 0) | (c.inverted & (c.pp_before == 0))
    c.minimum = c.zero
    c.atk_stage = jnp.where(c.category == 1, c.stage[:, 0], c.stage[:, 2])
    c.def_stage = jnp.where(c.category == 1, foe(c.stage[:, 1]), foe(c.stage[:, 3]))
    book.emit(Phase.BEFORE_USE, c)
    c.hit &= c.used & ~c.blocked
    c.executed_attack = c.hit & c.attack
    evade = foe((c.get("dodge") > 0) | (c.get("next_dodge") > 0)) & c.attack
    if book.openseer_extras:
        blind = open_status.before_hit(c)
        c.hit &= ~c.blocked
        evade |= blind
        draw = c.draw_int(c.hit & ~c.sure & ~evade & (c.aim < 100), 10000)
        c.hit &= open_math.hit(c.aim, c.sure, evade, draw)
        c.executed_attack &= ~c.blocked
    else:
        aim = jnp.clip(c.aim, 0, 100)
        c.hit &= c.sure | (~evade & c.chance(c.hit & ~c.sure, aim))
    c.set("next_dodge", foe(c.attack & c.used), 0)
    c.strike = c.hit & c.attack
    if book.openseer_extras:
        # Clear existing sleep before a new status from this attack is applied.
        c.status = c.status.at[:, 8].set(jnp.where(foe(c.strike), 0, c.status[:, 8]))
        rng, word = book.draw(c.rng)
        c.rng = jnp.where(c.strike.any(), rng, c.rng)
        # A blinded sure hit counts as contact, but its ordinary skill
        # effects take the miss branch (core.cpp:728).
        c.hit &= ~blind
    book.emit(Phase.SKILL_EFFECT, c)
    c.set("next_amp", c.strike, 0)
    c.set("next_crit", c.strike, 0)
    relations = jnp.asarray(s.scenario.relations)
    c.factor = relations[c.kind, foe(c.element), 0]
    c.defense_pct = c.zero + 100
    is_phys = c.category == 1
    c.attack_stat = jnp.where(is_phys, c.stats[:, 1], c.stats[:, 3])
    c.crit_rate = crit_rate
    c.ignore_cap = c.off
    c.skip_cost = c.off
    base_power = c.power
    book.emit(Phase.POWER, c)
    c.amp += jnp.where(base_power == c.power, c.generic_amp, 0)
    factor = jnp.where(c.no_weak & (c.factor > 0), jnp.maximum(1.0, c.factor), c.factor)
    stab = relations[c.kind, c.element, 1]
    if book.openseer_extras:
        zero_power = c.effect(2581)
        striking = c.strike & ((c.power > 0) | zero_power)
        burn = (c.status[:, 3] > 0) & (base_power == c.power)
        power = jnp.where(burn, c.power // 2, c.power)
        attempt = c.strike & ~c.guaranteed & ~foe(c.critical_immune)
        critical = c.draw_int(attempt, 10000) < c.crit_rate
        c.crit = c.strike & (c.guaranteed | critical) & ~foe(c.critical_immune)
        raw = open_math.damage(
            power,
            c.attack_stat,
            jnp.where(is_phys, foe(c.stats[:, 2]), foe(c.stats[:, 4])),
            c.atk_stage,
            jnp.where(c.ignore, jnp.minimum(0, c.def_stage), c.def_stage),
            c.defense_pct,
            factor * stab,
            rules.roll(word),
            c.crit,
            foe(c.crit_resist + c.get("resist_bonus")),
            c.count,
            allow_zero=zero_power,
        )
        raw = open_math.cut(raw, foe(c.trait_cut))
        raw = raw * (100 + c.trait_amp) // 100
        raw = open_status.attack_damage(raw, c.amp, c.status, c)
        raw = jnp.maximum(c.minimum, raw * c.extra // 100)
        divisor = jnp.where(c.halve_reduction, 2, 1)
        raw = open_math.cut(open_math.cut(raw, foe(c.reduce) // divisor), foe(c.cut) // divisor)
        c.damage = jnp.where(striking & ~blind & (factor > 0), raw, 0)
        c.stage = open_math.critical_stages(c.stage, c.crit, is_phys)
    else:
        striking = c.strike & (c.power > 0)
        rng, word = rules.draw(c.rng)
        c.rng = jnp.where(striking.any(), rng, c.rng)
        critical = c.draw_int(striking, 10000) < c.crit_rate
        c.crit = striking & (c.guaranteed | critical) & ~foe(c.critical_immune)
        raw = (
            rolled_damage(
                c.power,
                c.attack_stat,
                jnp.where(is_phys, foe(c.stats[:, 2]), foe(c.stats[:, 4])),
                c.atk_stage,
                jnp.where(c.ignore, jnp.minimum(0, c.def_stage), c.def_stage),
                c.defense_pct,
                factor * stab,
                rules.roll(word),
                c.crit,
            )
            * c.count
        )
        resistance = foe(jnp.minimum(100, c.crit_resist + c.get("resist_bonus")))
        raw -= jnp.where(c.crit, raw * resistance // 100, 0)
        # Each trait rounds separately, even when the skill has variable power.
        raw = raw * (100 - foe(c.trait_cut)) // 100
        raw = raw * (100 + c.trait_amp) // 100
        raw = raw * jnp.maximum(0, 100 + c.amp) // 100
        raw = raw * c.extra // 100
        raw = mitigate(raw, foe(c.cut), foe(c.reduce), c.halve_reduction)
        c.damage = jnp.where(striking & (factor > 0), jnp.maximum(c.minimum, raw), 0)
    book.emit(Phase.DAMAGE, c)
    if book.openseer_extras:
        barred = blind | (c.status[:, open_status.SUBMIT] > 0)
        c.damage = jnp.where(barred, 0, c.damage)
        c.instakill &= ~barred
    damage = foe(c.damage)
    damage = jnp.where(
        (c.max_damage > 0) & ~foe(c.ignore_cap), jnp.minimum(damage, c.max_damage), damage
    )
    damage = jnp.where(c.get("incoming_half") > 0, damage // 2, damage)
    c.set("incoming_half", damage > 0, 0)
    guarded = (c.get("block_once") > 0) & ~foe(c.bypass)
    c.set("block_once", guarded & foe(c.strike), c.get("block_once") - 1)
    damage = jnp.where(guarded | (c.get("invulnerable") > 0), 0, damage)
    absorbed = jnp.where(foe(c.pierce), 0, jnp.minimum(c.guard, damage))
    c.guard -= absorbed
    remaining = jnp.where(foe(c.instakill), c.hp, damage - absorbed)
    loss = jnp.minimum(c.hp, remaining)
    c.hp -= loss
    if book.openseer_extras:
        # OpenSeer's attack counters retain overkill after shield absorption.
        loss = remaining
    else:
        c.stage = choose(foe(c.crit), jnp.minimum(0, c.stage), c.stage)
    c.dealt = foe(loss)
    book.emit(Phase.RECEIVED, c)
    c.hit &= ~c.muted
    book.emit(Phase.HIT, c)
    book.emit(Phase.AFTER_USE, c)
    if not book.openseer_extras:
        c.lethal = c.hp <= 0
        book.emit(Phase.LETHAL, c)
    cost = jnp.where(c.inverted[:, None], c.maximum - c.pp, jnp.maximum(0, c.pp - 1))
    c.pp = jnp.where(
        (c.used & ~c.skip_cost)[:, None] & (jnp.arange(5) == c.slot[:, None]), cost, c.pp
    )
    record = jnp.stack(
        (jnp.where(c.used, c.move, 0), jnp.where(c.used, c.priority, 0), loss), axis=1
    )
    if book.openseer_extras:
        first = side == plan.execute_first
        _death_point(c, side, first)
        # Discard every speculative write (including RNG) if the first
        # phase already ended the fight. This works under vmap as well.
        skip = ~first & (active_rows(s.hp, s.active) <= 0).any()
        updated = _select(skip, s, c.finish())
        return (updated, history + jnp.where(skip, 0, record)), (c.hp <= 0).any()
    return (c.finish(), history + record), None


def rolled_damage(
    power, attack, defense, atk_stage, def_stage, defense_pct, multiplier, roll, crit
):
    """Level 100 damage. Keep the stage fractions until the roll and critical multiplier."""
    an, ad = stage_ratio(atk_stage)
    dn, dd = stage_ratio(def_stage)
    # Express both stats over the common denominator ad * dd * 100.
    atk = attack * an * dd * 100
    guard = jnp.maximum(defense * dn * ad * defense_pct, ad * dd * 100)
    scale = multiplier * roll * (1 + crit)
    # The numerator exceeds int32. Only this final ratio needs more than 24 bits
    # of precision. All state and other arithmetic stay unchanged.
    with jax.enable_x64():
        numerator = 21.0 * power.astype(jnp.float64) * atk + 50.0 * guard
        result = jnp.floor(numerator * scale / (6375.0 * guard.astype(jnp.float64)))
    return jnp.maximum(1, result.astype(jnp.int32))


def mitigate(raw, additive, multiplicative, halve):
    """Combine reductions before rounding the loss. Split the product to stay in int32."""
    scale = jnp.where(halve, 1, 2)
    ordinary = 200 - jnp.clip(additive, 0, 100) * scale
    extra = 200 - jnp.clip(multiplicative, 0, 100) * scale
    removed = 40000 - ordinary * extra
    return raw - ((raw // 40000) * removed + (raw % 40000) * removed // 40000)


def _select(mask, yes, no):
    return jax.tree.map(lambda x, y: jnp.where(mask, x, y), yes, no)


def _death_point(c, keep, enabled):
    c.lethal = enabled & (c.hp <= 0)
    # The second check starts from the post-action snapshot, which may
    # already have zero HP. Count a newly fallen fighter until adjudication.
    c.alive += (c.lethal & (active_rows(c.s.hp, c.s.active) <= 0)).astype(jnp.int32)
    c.rules.book.emit(Phase.LETHAL, c)
    simultaneous = jnp.all(enabled) & (c.hp <= 0).all()
    c.hp = jnp.where(simultaneous & (jnp.arange(2) == keep), 1, c.hp)


def _end_context(s, h, plan):
    c = Context(s)
    c.execute_first = plan.execute_first
    c.move, c.priority, c.received = h.T
    c.used = c.move != 0
    c.first = plan.first & c.used
    c.last = c.used & foe(c.first)
    c.dealt = foe(c.received)
    c.attack = plan.moves[:, 2] != 4
    return c


def _round(s, actions):
    s, plan = _plan(s, actions)
    order = jnp.stack((plan.execute_first, 1 - plan.execute_first))
    (s, h), stopped = jax.lax.scan(
        lambda state, i: _action(plan, state, i), (s, jnp.zeros_like(s.last)), order
    )
    c = _end_context(s, h, plan)
    book = s.scenario.book
    book.emit(Phase.BATTLE_END, c)
    if book.openseer_extras:
        second = 1 - plan.execute_first
        c.acting = jnp.arange(2) == second
        _death_point(c, second, ~stopped[0])
        c = _end_context(_select(stopped[0], s, c.finish()), h, plan)
        living = c.hp > 0
    book.emit(Phase.END, c)
    c.acting = ~c.off
    if book.openseer_extras:
        from ..mechanics import open_status

        open_status.end_turn(c)
    else:
        c.heal(~c.off, jnp.asarray(s.scenario.reserve))
        c.lethal = c.hp <= 0
        book.emit(Phase.LETHAL, c)
        c.status = jnp.maximum(0, c.status - 1)
    for k in s.scenario.book.durations:
        c.effects[k] = jnp.maximum(0, c.get(k) - 1)
    book.emit(Phase.TICK, c)
    if book.openseer_extras:
        _death_point(c, plan.execute_first, living)
        book.emit(Phase.JUDGE, c)
    return c.finish()._replace(round=s.round + 1, last=h)


def _prepare(s, actions, mask):
    fighting = ~s.pending.any()
    accepted = (mask & (jnp.arange(mask.shape[1]) == actions[:, None])).any(-1)
    if s.scenario.book.openseer:
        # OpenSeer can() accepts stocked special potions omitted by the
        # waste filter. The policy still only samples from legal_mask().
        accepted |= fighting & potions.can(s, actions)
    valid = accepted.all() & ~s.done
    a = jnp.where(valid, actions, PASS if s.scenario.book.openseer else HEAL).astype(jnp.int32)
    first = 1 - s.challenger
    if s.scenario.book.openseer_extras:
        # On subsequent regular turns hand speed is sampled even without swaps.
        random_order = fighting & (s.round > 0)
        rng, word = s.scenario.book.draw(s.rng)
        first = jnp.where(random_order, rules.bounded(word, 2), first)
        s = s._replace(rng=jnp.where(random_order & valid, rng, s.rng))
    swaps = is_switch(s.scenario, a)
    first = jnp.where(swaps.all(), first, swaps[1].astype(jnp.int32))
    return s, a, valid, fighting, first


def _one_switch(s, actions, fighting, side):
    return _switch(s, jnp.where(jnp.arange(2) == side, actions, PASS), fighting)


def _resolve(s, entered, a, valid, fighting):
    if s.scenario.book.openseer:
        # A vmapped cond otherwise broadcasts the scenario tables into both
        # branches. Only dynamic state leaves need a select.
        result = _select(fighting, _round(entered, a), entered)
    else:
        result = jax.lax.cond(fighting, lambda x: _round(x, a), lambda x: x, entered)
    alive = (result.hp > 0).sum(-1)
    done = (alive == 0).any() | (result.round >= s.scenario.round_limit)
    outcome = jnp.where(done, jnp.sign(alive[0] - alive[1]), 0)
    result = result._replace(
        done=done, outcome=outcome, pending=(active_rows(result.hp, result.active) == 0) & ~done
    )
    return Transition(
        _select(valid, result, s), jnp.where(valid, outcome, 0) * jnp.array([1.0, -1.0]), ~valid
    )


def step(s, actions):
    cuda_device()
    if actions.shape != (2,) or not jnp.issubdtype(actions.dtype, jnp.integer):
        raise ValueError("expected two integer indices")
    if s.scenario.full:
        from ..full.battle import step as full_step

        return full_step(s, actions, legal_mask(s))
    if s.draft is not None:
        return jax.lax.cond(s.drafting, _draft_step, _battle_step, s, actions)
    return _battle_step(s, actions)


def _draft_step(s, actions):
    pool = s.scenario.pool
    draft, bad = bp.advance(s.draft, actions, pool, bp.mask(s.draft, pool))
    next_state = s._replace(draft=draft)
    result = jax.lax.cond(draft.stage == bp.BATTLE, _begin_draft, lambda x: x, next_state)
    return Transition(result, jnp.zeros(2, jnp.float32), bad.any())


def _battle_step(s, actions):
    s, a, valid, fighting, first = _prepare(s, actions, legal_mask(s))
    if s.scenario.book.openseer_extras:

        def switch(i, state):
            return _one_switch(state, a, fighting, jnp.where(i == 0, first, 1 - first))

        entered = jax.lax.fori_loop(0, is_switch(s.scenario, a).sum(), switch, s)
    else:
        entered = _switch(s, a, fighting)
    return _resolve(s, entered, a, valid, fighting)


def _packed_switches(s, actions, fighting, first):
    """Run the switch hooks only for occupied blocks, preserving within-lane order."""
    batch = actions.shape[0]
    width = min(batch, max(32, min(256, (batch + 3) // 4)))
    capacity = ((batch + width - 1) // width) * width
    swaps = is_switch(s.scenario, actions)
    lanes = jnp.arange(batch, dtype=jnp.int32)

    # Process the first switches of all lanes, then the second switches.
    # A lane is unique within each pass, so scattered writes cannot race.
    def sweep(i, state):
        take = jnp.where(i == 0, swaps.any(-1), swaps.all(-1))
        ranks = jnp.cumsum(take, dtype=jnp.int32)
        # Fill a sorted prefix with the occupied lanes. Distinct out-of-bounds
        # indices in the tail let the writeback skip padding without conflicts.
        ids = batch + jnp.arange(capacity, dtype=jnp.int32)
        ids = ids.at[jnp.where(take, ranks - 1, capacity)].set(lanes, mode="drop")

        def block(j, current):
            index = jax.lax.dynamic_slice_in_dim(ids, j * width, width)
            source = jnp.minimum(index, batch - 1)
            side = jnp.where(i == 0, first[source], 1 - first[source])
            sub = jax.tree.map(lambda x: x[source], current)
            updated = jax.vmap(_one_switch)(sub, actions[source], fighting[source], side)

            def scatter(x, y):
                return x.at[index].set(y, mode="drop", indices_are_sorted=True, unique_indices=True)

            return jax.tree.map(scatter, current, updated)

        return jax.lax.fori_loop(0, (ranks[-1] + width - 1) // width, block, state)

    passes = swaps.any().astype(jnp.int32) + swaps.all(-1).any()
    return jax.lax.fori_loop(0, passes, sweep, s)


def step_observed(states, actions, masks):
    """Batched transition. Masks must come from these exact observations."""
    cuda_device()
    if states.scenario.full:
        from ..full.battle import step as full_step

        return jax.vmap(full_step)(states, actions, masks)
    if not states.scenario.book.openseer:
        return jax.vmap(step)(states, actions)
    if states.draft is None:
        return _combat_batch(states, actions, masks)
    # Batches contain independent episode clocks. Never dispatch a BP slot as a
    # switch or item, even speculatively in a partially drafting batch.
    drafting = states.drafting
    safe = jnp.where(drafting[:, None], PASS, actions)
    tr = jax.lax.cond(
        drafting.all(),
        lambda: Transition(states, jnp.zeros(actions.shape), jnp.zeros_like(drafting)),
        lambda: _combat_batch(states, safe, masks),
    )
    draft, bad = jax.vmap(lambda d, a, m: bp.advance(d, a, states.scenario.pool, m))(
        states.draft, actions, masks
    )
    incoming = states._replace(draft=draft)
    begin = drafting & (draft.stage == bp.BATTLE)
    incoming = jax.lax.cond(
        begin.any(),
        lambda x: jax.vmap(_select)(begin, jax.vmap(_begin_draft)(x), x),
        lambda x: x,
        incoming,
    )
    return Transition(
        jax.vmap(_select)(drafting, incoming, tr.state),
        jnp.where(drafting[:, None], 0, tr.rewards),
        jnp.where(drafting, bad.any(-1), tr.invalid),
    )


def _combat_batch(states, actions, masks):
    s, a, valid, fighting, first = jax.vmap(_prepare)(states, actions, masks)
    if s.scenario.book.openseer_extras:
        entered = _packed_switches(s, a, fighting, first)
    else:
        entered = jax.vmap(_switch)(s, a, fighting)
    return jax.vmap(_resolve)(s, entered, a, valid, fighting)
