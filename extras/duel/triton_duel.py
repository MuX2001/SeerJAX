"""OpenSeer restricted duel. One Triton lane owns one battle throughout the scan."""

import triton
import triton.language as tl

_INCREMENT = tl.constexpr(0x9E3779B97F4A7C15)


@triton.jit
def _draw(rng, n: tl.constexpr):
    z = rng + _INCREMENT
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return (((z >> 32) * n) >> 32).to(tl.int32)


@triton.jit
def _duel(
    start, acts, output, events, n, T: tl.constexpr, DEBUG: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    state = ()
    for j in tl.static_range(23):
        state += (tl.load(start + i * 23 + j, ok, 0),)
    (
        turn,
        hp,
        foe,
        a0,
        a1,
        b0,
        b1,
        stage,
        spd,
        spa,
        defense,
        speed,
        lyric,
        drain,
        guard,
        prio,
        delay,
        lo,
        hi,
        ma,
        mb,
        count,
        reward,
    ) = state
    rng = lo.to(tl.uint32).to(tl.uint64) | (hi.to(tl.uint64) << 32)
    for t in tl.range(0, T, loop_unroll_factor=1):
        # Resolve unsupported and depleted skill slots as passes.
        step = t * n + i
        x = tl.load(acts + 2 * step, ok, 0)
        y = tl.load(acts + 2 * step + 1, ok, 0)
        x = tl.where((x == 0) | (x == 1), x, 11)
        x = tl.where(((ma >> x) & 1) != 0, x, 11)
        y = tl.where((y == 0) | (y == 1), y, 11)
        y = tl.where(((mb >> y) & 1) != 0, y, 11)
        sea = x == 0
        book = x == 1
        rng += (turn > 1).to(tl.uint64) * _INCREMENT
        check_a = book & (stage == 0)
        ahit = sea | (book & (~check_a | (_draw(rng, 10000) < 9500)))
        rng += check_a.to(tl.uint64) * _INCREMENT
        boost = sea.to(tl.int32) * tl.where(lyric > 0, 1, 2)
        stage = tl.minimum(stage + boost, 6)
        spd = tl.minimum(spd + boost, 6)
        spa = tl.minimum(spa + boost + 2 * (book & ahit).to(tl.int32), 6)
        speed = tl.maximum(speed - (book & ahit).to(tl.int32), -6)
        fixed = tl.where(sea | (book & (drain > 0)), tl.where(2 * hp < 571, 600, 300), 0)
        hp = tl.minimum(571, hp + fixed)
        foe = tl.maximum(0, foe - fixed)
        a0 -= sea.to(tl.int32)
        a1 -= book.to(tl.int32)

        wind = (foe > 0) & (y == 0)
        shell = (foe > 0) & (y == 1)
        hit = wind & (_draw(rng, 10000) < 9500)
        rng += wind.to(tl.uint64) * _INCREMENT
        roll = tl.where(hit, _draw(rng, 39) + 217, 0)
        crit = hit & (_draw(rng + _INCREMENT, 10000) < 625)
        rng += hit.to(tl.uint64) * _INCREMENT * 2
        spd = tl.where(crit, 0, spd)
        # floor(1.5 * (42 * 40 * 183 / floor(321 * (2 + spd)/2) / 50 + 2))
        base = tl.where(
            spd < 3,
            tl.where(spd == 0, 31, tl.where(spd == 1, 22, 17)),
            tl.where(spd == 3, 14, 16 - spd),
        )
        raw = (base * roll // 255) * (1 + crit.to(tl.int32))
        taken = raw - raw * (15 * lyric) // 100
        hp = tl.maximum(hp - taken, 0)
        defense = tl.minimum(defense + shell.to(tl.int32), 6)
        b0 -= wind.to(tl.int32)
        b1 -= shell.to(tl.int32)
        drain = tl.where(sea, 3, tl.maximum(0, drain - 1))
        guard = tl.where(sea, 2, tl.maximum(0, guard - 1))
        prio = tl.where(sea, 2, tl.maximum(0, prio - 1))
        delay = ((lyric > 0) & (taken > 0) & (defense > 0)).to(tl.int32)
        old = lyric
        lyric += (sea & ~(wind | shell)).to(tl.int32)
        done = (hp == 0) | (foe == 0) | (turn == 49)
        r = (foe == 0).to(tl.int32) - (hp == 0).to(tl.int32)
        turn += (~done).to(tl.int32)
        count += done.to(tl.int32)
        reward += r
        ma = 2048 + (a0 > 0).to(tl.int32) + 2 * (a1 > 0).to(tl.int32)
        mb = 2048 + (b0 > 0).to(tl.int32) + 2 * (b1 > 0).to(tl.int32)
        if DEBUG:
            nfx = (
                (drain > 0).to(tl.int32)
                + (guard > 0).to(tl.int32)
                + (prio > 0).to(tl.int32)
                + delay
            )
            trace = (
                turn,
                hp,
                foe,
                a0,
                a1,
                b0,
                b1,
                stage,
                spd,
                spa,
                defense,
                speed,
                lyric,
                drain,
                guard,
                prio,
                delay,
                rng.to(tl.int32),
                (rng >> 32).to(tl.int32),
                tl.where(done, 0, ma),
                tl.where(done, 0, mb),
                done,
                r,
                x == 11,
                x != 11,
                (wind | shell).to(tl.int32) * (1 + (x != 11).to(tl.int32)),
                ahit,
                hit | shell,
                fixed,
                taken,
                crit,
                roll,
                old,
                nfx,
                x,
                y,
            )
            for j in tl.static_range(36):
                tl.store(events + step * 36 + j, trace[j].to(tl.int32), ok)

        turn = tl.where(done, 1, turn)
        hp = tl.where(done, 571, hp)
        foe = tl.where(done, 537, foe)
        a0 = tl.where(done, 5, a0)
        a1 = tl.where(done, 40, a1)
        b0 = tl.where(done, 35, b0)
        b1 = tl.where(done, 40, b1)
        stage = tl.where(done, 0, stage)
        spd = tl.where(done, 0, spd)
        spa = tl.where(done, 0, spa)
        defense = tl.where(done, 0, defense)
        speed = tl.where(done, 0, speed)
        lyric = tl.where(done, 0, lyric)
        drain = tl.where(done, 0, drain)
        guard = tl.where(done, 0, guard)
        prio = tl.where(done, 0, prio)
        delay = tl.where(done, 0, delay)
        ma = tl.where(done, 2051, ma)
        mb = tl.where(done, 2051, mb)

    result = (
        turn,
        hp,
        foe,
        a0,
        a1,
        b0,
        b1,
        stage,
        spd,
        spa,
        defense,
        speed,
        lyric,
        drain,
        guard,
        prio,
        delay,
        rng.to(tl.int32),
        (rng >> 32).to(tl.int32),
        ma,
        mb,
        count,
        reward,
    )
    for j in tl.static_range(23):
        tl.store(output + i * 23 + j, result[j], ok)
