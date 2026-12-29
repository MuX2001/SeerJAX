"""Trace-local view of a pair of actors. Only arrays cross a phase/scan boundary."""

import jax.numpy as jnp

from .. import rules
from .program import Source
from .state import active_rows, replace_active


def foe(x):
    """Change perspective from source to target, including per-stat vectors."""
    return x[::-1]


def choose(mask, yes, no):
    return jnp.where(mask[..., None], yes, no)


def stage_ratio(stage):
    return 2 + jnp.maximum(stage, 0), 2 + jnp.maximum(-stage, 0)


def staged(value, stage):
    num, den = stage_ratio(stage)
    return value * num // den


class Context:
    """An ephemeral builder of the pure transition, never a Python runtime callback."""

    def __init__(self, s):
        self.s = s
        self.rules = s.scenario
        self.team_builds = self.rules.build(s.team)
        self.build = active_rows(self.team_builds, s.active)
        self.ids, self.soul, self.suit, self.trait, self.primary, self.secondary, self.element = (
            self.build[:, :7].T
        )
        index = active_rows(s.team, s.active)
        (
            self.fixed_resist,
            self.percent_resist,
            self.crit_resist,
            self.primary_pct,
            self.secondary_pct,
            self.other_pct,
        ) = jnp.asarray(self.rules.resistances)[index].T
        self.stats = active_rows(s.stats, s.active)
        self.base = self.stats[:, 0]
        self.kit = self.rules.move(self.build[:, 13:])
        self.maximum = self.kit[:, :, 5]
        self.hp = active_rows(s.hp, s.active)
        self.pp = active_rows(s.pp, s.active)
        self.stage = s.stages
        self.status = s.status
        # Read columns on demand. Only columns assigned by the bound hooks
        # are carried through a phase writeback.
        self.effects = {}
        self._read = {}
        if "element_override" in self.rules.book.slots:
            override = self.get("element_override")
            self.element = jnp.where(override > 0, override - 1, self.element)
        self.rng = s.rng
        self.alive = (s.hp > 0).sum(-1)
        self.zero = jnp.zeros(2, jnp.int32)
        self.off = jnp.zeros(2, bool)
        self.cleared = self.off
        self.timers = jnp.array(
            [self.rules.book.slots[k] for k in sorted(self.rules.book.durations)], jnp.int32
        )
        self.cap = self.base + self.get("bonus_hp")
        self.guard = self.get("guard")
        self.barrier = self.get("barrier")

    def set_opening_stats(self, stats):
        """Update both active and reserve fighters before entry effects run."""
        self.s = self.s._replace(stats=stats, hp=stats[:, :, 0])
        self.stats = active_rows(stats, self.s.active)
        self.base = self.stats[:, 0]
        self.cap = self.base + self.get("bonus_hp")
        self.hp = self.cap

    def change_max_hp(self, slots, delta):
        """Change one party member's cap per side, including when on the bench."""
        stats = self.s.stats.at[jnp.arange(2), slots, 0].add(delta)
        self.s = self.s._replace(stats=stats)
        self.stats = active_rows(stats, self.s.active)
        self.base = self.stats[:, 0]
        self.cap += jnp.where(slots == self.s.active, delta, 0)

    def restore_slots(self, slots, mask, amount):
        """Restore PP for a specified party member, respecting current action updates."""
        pp = replace_active(self.s.pp, self.s.active, self.pp)
        kit = active_rows(self.team_builds, slots)[:, 13:]
        maximum = self.rules.move(kit)[:, :, 5]
        before = active_rows(pp, slots)
        updated = choose(mask, jnp.minimum(maximum, before + amount), before)
        pp = replace_active(pp, slots, updated)
        self.s = self.s._replace(pp=pp)
        self.pp = active_rows(pp, self.s.active)

    def finish(self):
        self.effects.update(guard=self.guard, barrier=self.barrier, bonus_hp=self.cap - self.base)
        slots = self.rules.book.slots
        if self.rules.book.openseer:
            keys = sorted(self.effects, key=slots.__getitem__)
            cols = jnp.array([slots[k] for k in keys], jnp.int32)
            patch = jnp.stack([self.effects[k] for k in keys], axis=-1).astype(jnp.int32)
            values = self.s.effects.at[:, cols].set(
                patch, indices_are_sorted=True, unique_indices=True
            )
        else:
            values = jnp.stack([self.get(k) for k in slots], axis=-1).astype(jnp.int32)
        return self.s._replace(
            rng=self.rng,
            hp=replace_active(self.s.hp, self.s.active, self.hp),
            pp=replace_active(self.s.pp, self.s.active, self.pp),
            stages=self.stage,
            status=self.status,
            effects=values,
        )

    def effect(self, *ids):
        mask = self.off
        for i in ids:
            mask = mask | self.rules.book.effect(self.move, i)
        return mask

    def arg(self, eid, index=0):
        return self.rules.book.argument(self.move, eid, index)

    def selector(self, source):
        if source == Source.MOVE:
            return self.move
        if source == Source.SOUL:
            return self.soul
        if source == Source.SUIT:
            return self.suit
        if source == Source.TRAIT:
            return self.trait
        raise ValueError(source)

    def has(self, soul):
        return ((self.team_builds[:, :, 1] == soul) & (self.s.hp > 0) & ~self.s.vanished).any(-1)

    def get(self, key):
        if key in self.effects:
            return self.effects[key]
        if key not in self._read:
            self._read[key] = self.s.effect(key)
        return self._read[key]

    def set(self, key, mask, value):
        self.effects[key] = jnp.where(mask, value, self.get(key)).astype(jnp.int32)

    def grant(self, key, mask, value):
        self.set(key, mask, jnp.maximum(value, self.get(key)))

    def clear_turns(self, mask):
        mask = mask & (self.get("protected_turns") == 0)
        cleared = self.off
        for name in sorted(self.rules.book.durations):
            cleared = cleared | (self.get(name) > 0)
            self.set(name, mask, 0)
        self.cleared |= cleared & mask
        return cleared & mask

    def change(self, mask, value):
        delta = jnp.broadcast_to(jnp.asarray(value, jnp.int32), self.stage.shape)
        immune = self.get("immune_down") > 0
        if self.rules.book.openseer_extras and "window" in self.rules.book.slots:
            immune |= (self.soul == 2059) & (self.get("window") > 0)
        delta = jnp.where((delta < 0) & immune[:, None], 0, delta)
        if "prevent_up" in self.rules.book.slots:
            delta = jnp.where((delta > 0) & (self.get("prevent_up") > 0)[:, None], 0, delta)
        updated = jnp.clip(self.stage + delta, -6, 6)
        changed = mask & (updated != self.stage).any(-1)
        self.stage = choose(mask, updated, self.stage)
        return changed

    def boost(self, mask, value):
        return self.change(mask, jnp.broadcast_to(jnp.asarray(value), (2,))[:, None])

    def heal(self, mask, amount, *, skill=False, potion=False):
        amount = jnp.maximum(amount, 0)
        if skill:
            mask = mask & (self.get("no_heal") == 0)
        if "potion_lock" in self.rules.book.slots:
            from ..mechanics import potion_souls

            mask = potion_souls.heal_in(self, mask & (self.hp > 0) & (amount > 0), amount, potion)
        if "drain_no_heal" in self.rules.book.slots:
            mask &= ~foe((self.get("drain_no_heal") > 0) & (self.hp > 0))
        if potion or self.rules.book.openseer_extras:
            from ..mechanics.conditions import CLIENT_TO_ENGINE

            boosted = self.status[:, CLIENT_TO_ENGINE[38]] > 0
            amount += jnp.where(boosted, amount * 30 // 100, 0)
        if self.rules.book.openseer:
            # OpenSeer truncates each removed portion (seer.h, heal_less).
            if self.rules.book.openseer_extras and "royal_suppress" in self.rules.book.slots:
                amount -= jnp.where(foe((self.soul == 1723) & (self.hp > 0)), amount // 2, 0)
                amount = jnp.where(foe(self.get("royal_suppress") > 0), 0, amount)
            if (
                "tianfeng_activations" in self.rules.book.slots
                and 2090 in self.rules.metadata["bindings"].values()
            ):
                imperial = (self.soul == 2090) & (self.get("entry_buff") > 0)
                imperial &= (self.get("entries") >= 4) & (self.hp > 0)
                amount -= jnp.where(foe(imperial), amount // 2, 0)
            amount -= jnp.where(self.get("less_heal") > 0, amount // 2, 0)
            amount -= jnp.where(self.get("heal_block") > 0, amount * 99 // 100, 0)
        else:
            amount = jnp.where(self.get("less_heal") > 0, amount // 2, amount)
            amount = jnp.where(self.get("heal_block") > 0, amount // 100, amount)
        if "stop_healing" in self.rules.book.slots:
            amount = jnp.where(self.get("stop_healing") > 0, 0, amount)
        applied = jnp.where(mask & (self.hp > 0), jnp.minimum(self.cap - self.hp, amount), 0)
        self.hp = self.hp + applied
        return applied

    def heal_bench(self, mask, amount):
        reserve = (jnp.arange(self.rules.size) != self.s.active[:, None]) & (self.s.hp > 0)
        amt = jnp.broadcast_to(jnp.asarray(amount), (2,))
        healed = jnp.minimum(self.s.stats[:, :, 0], self.s.hp + amt[:, None])
        self.s = self.s._replace(hp=jnp.where(reserve & mask[:, None], healed, self.s.hp))

    def restore(self, mask, amount):
        self.pp = choose(
            mask,
            jnp.minimum(
                self.maximum, self.pp + jnp.broadcast_to(jnp.asarray(amount), (2,))[:, None]
            ),
            self.pp,
        )

    def hurt(self, mask, amount, *, true=False, percent=False):
        """Arguments are victim indexed. Ignore fainted fighters. True damage bypasses barriers."""
        raw = jnp.where(mask & (self.hp > 0), jnp.maximum(0, amount), 0)
        if "silence_damage" in self.rules.book.slots:
            raw = jnp.where(foe(self.get("silence_damage") > 0), 0, raw)
        if not true:
            bonus = jnp.where(self.get("guard_extra") > 0, self.get("bonus_pct"), 0)
            cut = jnp.where(self.get("guard_percent") > 0, self.get("resist_pct"), 0)
            if "royal_pink" in self.rules.book.slots:
                bonus += 25 * (self.get("royal_barrier") > 0) + 50 * (self.get("royal_pink") > 0)
            if "indirect_amp" in self.rules.book.slots:
                bonus += self.get("indirect_amp")
                raw = jnp.where(foe(self.status[:, 28] > 0), 0, raw)
                cut = jnp.minimum(100, cut + self.get("indirect_guard"))
                self.set("indirect_guard", raw > 0, 0)
            raw = (raw + raw * foe(bonus) // 100) * (100 - cut) // 100
            if "ghost_pink" in self.rules.book.slots:
                amplified = (foe(self.get("ghost_pink")) > 0) & jnp.asarray(percent)
                raw += jnp.where(amplified, raw // 4, 0)
                raw -= jnp.where(self.get("hope") >= 100, raw // 4, 0)
            resistance = jnp.where(percent, self.percent_resist, self.fixed_resist)
            pct = jnp.minimum(100, resistance + self.get("resist_extra") + self.get("resist_bonus"))
            raw = raw - raw * pct // 100
            raw = jnp.where(self.get("invulnerable") > 0, 0, raw)
            reflected = jnp.where(self.get("turn_pink") > 0, raw, 0)
            raw = raw - reflected + foe(reflected)
            raw = jnp.where(self.get("immune_extra") > 0, 0, raw)
            if "half_extra_once" in self.rules.book.slots:
                raw = jnp.where(
                    (self.get("guard_caps_extra") > 0) & (self.guard > 0),
                    jnp.minimum(self.guard, raw),
                    raw,
                )
                raw = jnp.where(
                    (self.get("halve_fixed") > 0) & ~jnp.asarray(percent), raw // 2, raw
                )
                half = (self.get("half_extra_once") > 0) & (raw > 0)
                self.set("half_extra_once", half, 0)
                raw = jnp.where(half, raw // 2, raw)
            absorbed = jnp.minimum(self.barrier, raw)
            self.barrier = self.barrier - absorbed
            raw = raw - absorbed
        loss = jnp.minimum(raw, self.hp)
        self.hp = self.hp - loss
        return loss

    def deal(self, mask, amount, *, true=False, percent=False):
        return foe(
            self.hurt(
                foe(mask),
                foe(jnp.broadcast_to(jnp.asarray(amount), (2,))),
                true=true,
                percent=foe(jnp.broadcast_to(jnp.asarray(percent), (2,))),
            )
        )

    def drain(self, mask, amount, *, percent=True):
        loss = self.deal(mask, amount, percent=percent)
        self.heal(mask, amount if self.rules.book.openseer_extras else loss, skill=True)
        return loss

    def random_words(self, mask):
        # Keep a scalar cursor per battle. A side draws only for an actual attempt.
        nxt, a = self.rules.book.draw(self.rng)
        end, b = self.rules.book.draw(nxt)
        words = jnp.stack([a, jnp.where(mask[0], b, a)])
        self.rng = jnp.where(mask.all(), end, jnp.where(mask.any(), nxt, self.rng))
        return words

    def draw_shared(self, mask, upper):
        """Single draw shared by both seats for a joint event."""
        nxt, word = self.rules.book.draw(self.rng)
        self.rng = jnp.where(mask.any(), nxt, self.rng)
        if self.rules.book.openseer_extras:
            return rules.bounded(word, upper)
        return word % upper

    def chance(self, mask, pct):
        if self.rules.book.openseer_extras:
            attempt = mask & (pct > 0) & (pct < 100)
            return mask & ((pct >= 100) | (attempt & (self.draw_int(attempt, 100) < pct)))
        return mask & (self.draw_int(mask, 100) < pct)

    def draw_int(self, mask, upper):
        """Uniform integer in [0, upper), using an exact 32-bit product for small bounds."""
        if self.rules.book.openseer_extras:
            mask = mask & (upper > 1)
            upper = jnp.maximum(1, upper)
        return rules.bounded(self.random_words(mask), upper)

    def sample_slots(self, eligible, count):
        """Select PP slots without replacement. Taking all slots needs no randomness."""
        enough = count >= eligible.sum(-1)
        chosen = eligible & enough[:, None]
        for i in range(eligible.shape[-1] - 1):
            remaining = eligible & ~chosen
            take = ~enough & (i < count)
            rank = self.draw_int(take, remaining.sum(-1)) + 1
            chosen |= remaining & take[:, None] & (remaining.cumsum(-1) == rank[:, None])
        return chosen

    def afflict(self, mask, code, turns=None, *, convert=False):
        """Take attacker-indexed inputs. Check the receiving side's status defenses."""
        fixed = code if type(code) is int and self.rules.book.openseer_extras else None
        code = jnp.broadcast_to(jnp.asarray(code), (2,))
        victim = foe(mask) & (self.hp > 0) & (foe(code) > 0)
        if "silence_status" in self.rules.book.slots:
            victim &= ~foe(self.get("silence_status") > 0)
        if convert:
            # Conversion bypasses immunity, reflection, resistance and charge consumption.
            reflection = self.off
            ok = victim
            kind = foe(code)
        else:
            protected = (self.get("immune") > 0) | (self.get("charges") > 0)
            if "guiling" in self.rules.book.slots:
                protected |= self.get("guiling") > 0
            kind = foe(code)
            if "status_guard" in self.rules.book.slots:
                protected |= self.get("status_guard") == kind
                protected |= (self.get("royal_barrier") > 0) & (kind == 5)
            consume = victim & (self.get("immune") == 0) & (self.get("charges") > 0)
            self.set("charges", consume, self.get("charges") - 1)
            pct = jnp.where(
                kind == self.primary,
                self.primary_pct,
                jnp.where(kind == self.secondary, self.secondary_pct, self.other_pct),
            )
            eligible = victim & ~protected
            applied = eligible & ~self.chance(eligible, pct)
            reflect = self.get("reflect") > 0
            if self.rules.book.openseer_extras and "window" in self.rules.book.slots:
                reflect |= (self.soul == 2059) & (self.get("window") > 0)
            reflection = applied & reflect
            if "reflect_once" in self.rules.book.slots:
                reflect = applied & (self.get("reflect_once") > 0)
                reflection |= reflect
                self.set("reflect_once", reflect, 0)
            ok = applied & ~reflection | foe(reflection) & ~protected & (self.hp > 0)
            kind = jnp.where(foe(reflection), code, kind)
        if turns is None:
            duration = 2 + self.chance(ok, 50)
        else:
            turns = jnp.broadcast_to(jnp.asarray(turns), (2,))
            duration = jnp.where(foe(reflection), turns, foe(turns))
        if convert:
            self.status = choose(ok, 0, self.status)
        if fixed is not None:
            # Especially for 琼花仙荼 on healing, only one status column
            # can change, including after reflection.
            updated = jnp.where(ok, duration, self.status[:, fixed])
            self.status = self.status.at[:, fixed].set(updated)
        else:
            target = (jnp.arange(self.status.shape[1]) == kind[:, None]) & ok[:, None]
            self.status = jnp.where(target, duration[:, None], self.status)
        return foe(ok)
