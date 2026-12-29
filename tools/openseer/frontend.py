"""Offline freestanding frontend for the pinned OpenSeer combat rules.

Compile the upstream translation units in their original order. The environment
and its stack are per lane. All registry and observation table allocation happens
once in initialize(), before the immutable memory image is extracted.
"""

import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

# Only the subset used by the pinned rule sources. All vectors are built before
# play, own trivially copyable elements, and live for the image's entire lifetime.
_STD = r"""
#pragma once
#include <stddef.h>
#include <stdint.h>
struct FILE;
#define memcpy __builtin_memcpy
#define memmove __builtin_memmove
#define memset __builtin_memset
namespace std {
template<class T> struct initializer_list {
    const T* p;
    size_t n;
    constexpr initializer_list(const T* x, size_t k) : p(x), n(k) {}
    constexpr initializer_list() : p(nullptr), n(0) {}
    constexpr const T* begin() const { return p; }
    constexpr const T* end() const { return p + n; }
    constexpr size_t size() const { return n; }
};
template<class T> constexpr T min(T a, T b) { return b < a ? b : a; }
template<class T> constexpr T max(T a, T b) { return a < b ? b : a; }
template<class T> constexpr T clamp(T x, T a, T b) { return min(max(x, a), b); }
template<class T> constexpr T min(initializer_list<T> xs) {
    T r = *xs.begin(); for (T x: xs) r = min(x, r); return r;
}
template<class T> constexpr T max(initializer_list<T> xs) {
    T r = *xs.begin(); for (T x: xs) r = max(x, r); return r;
}
template<class T> constexpr void swap(T& a, T& b) { T x = a; a = b; b = x; }
constexpr int abs(int a) { return a < 0 ? -a : a; }
template<class T, class U> struct pair {
    T first; U second;
    bool operator<(const pair& x) const {
        return first < x.first || (first == x.first && second < x.second);
    }
};
template<class T, class U> T* lower_bound(T* a, T* b, const U& key) {
    while (a < b) {
        T* m = a + (b - a) / 2;
        if (*m < key) a = m + 1; else b = m;
    }
    return a;
}
// Registry construction only. Use a nonrecursive heapsort for the skill index.
template<class T> void sort(T* a, T* b) {
    const auto sift = [&](size_t i, size_t n) {
        while (2*i + 1 < n) {
            size_t c = 2*i + 1;
            if (c + 1 < n && a[c] < a[c + 1]) ++c;
            if (!(a[i] < a[c])) return;
            swap(a[i], a[c]); i = c;
        }
    };
    const size_t n = b - a;
    for (size_t i = n/2; i; --i) sift(i - 1, n);
    for (size_t i = n; i > 1; --i) { swap(a[0], a[i - 1]); sift(0, i - 1); }
}
template<class T, size_t N> struct array {
    T v[N];
    T& operator[](size_t i) { return v[i]; }
    const T& operator[](size_t i) const { return v[i]; }
};
alignas(16) inline unsigned char arena[1024*1024];
inline size_t offset;
template<class T> struct vector {
    T* p = nullptr;
    size_t n = 0, cap = 0;
    vector() = default;
    vector(initializer_list<T> xs) {
        reserve(xs.size());
        for (auto& x : xs) p[n++] = x;
    }
    void reserve(size_t k) {
        static_assert(__is_trivially_copyable(T) && alignof(T) <= 16);
        if (k <= cap) return;
        size_t start = (offset + 15) & ~size_t(15);
        if (k > (sizeof arena - start) / sizeof(T)) __builtin_trap();
        T* q = reinterpret_cast<T*>(arena + start);
        offset = start + sizeof(T) * k;
        if (n) memcpy(q, p, n * sizeof(T));
        p = q; cap = k;
    }
    void push_back(T x) { if (n == cap) reserve(cap ? cap * 2 : 1); p[n++] = x; }
    void assign(size_t k, T x) { reserve(k); n = k; for (size_t i=0; i<k; ++i) p[i] = x; }
    const T* begin() const { return p; }
    const T* end() const { return p + n; }
    const T* data() const { return p; }
    size_t size() const { return n; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};
}
"""

_ENV = r"""
#pragma once
#include "seer.h"
#include "obs_cnt.h"
#undef TR
#define TR(...) ((void)0)
struct Env {
    seer::B b;
    seer::Spec specs[12];
    seer::u8 mask[2][seer::N_ACT];
    seer::i32 g_last;
    bool cube_conv;
};
extern Env env;
"""

_ABI = r"""
using namespace seer;
Env env;
extern "C" void __wasm_call_ctors();
extern "C" void initialize() {
    static bool ready;
    if (ready) return;
    __wasm_call_ctors();
    skill_hooks_init();
    // Materialize the lazy counter tables before the immutable snapshot.
    for (int sm = 1; sm < NSM; ++sm) (void)sm_counters(sm);
    ready = true;
}
extern "C" int addr_env() { return (int)&env; }
extern "C" int size_env() { return sizeof(Env); }
extern "C" int addr_b() { return (int)&env.b; }
extern "C" int size_b() { return sizeof(B); }
extern "C" int addr_specs() { return (int)env.specs; }
extern "C" int addr_mask() { return (int)env.mask; }
extern "C" void refresh() {
    legal(env.b, 0, env.mask[0]);
    legal(env.b, 1, env.mask[1]);
}
extern "C" void begin(int n0, int n1, int host, int seed_lo, int seed_hi,
                      int items, int pots, int mode, int max_turn, int flee) {
    B& b = env.b;
    default_cfg(b.cfg);
    b.cfg.items = items; b.cfg.pots = pots; b.cfg.mode = mode;
    b.cfg.max_turn = max_turn; b.cfg.flee = flee;
    // capi.cpp seer_begin seeds the engine with mix(seed, 1).
    b.rng = (u64(u32(seed_hi)) << 32) | u32(seed_lo);
    b.rng = rnd64(b);
    env.g_last = 0; env.cube_conv = false;
    battle_begin(b, env.specs, n0, env.specs + 6, n1, host);
    refresh();
}
extern "C" int advance(int a0, int a1) {
    B& b = env.b;
    if (b.phase == PH_END || !can(b, 0, env.mask[0], a0) || !can(b, 1, env.mask[1], a1))
        return 0;
    step_unchecked(b, a0, a1);
    refresh();
    return 1;
}
extern "C" void sm_counts(int side, int slot, int hide, float* out, int n) {
    put_sm_counters(env.b, side, env.b.s[side].pet[slot], hide, out, n);
}
extern "C" void suit_counts(int side, float* out, int n) {
    put_suit_counters(env.b, env.b.s[side], out, n);
}
"""

_EXPORTS = (
    "__stack_pointer",
    "__heap_base",
    "__data_end",
    "initialize",
    "addr_env",
    "size_env",
    "addr_b",
    "size_b",
    "addr_specs",
    "addr_mask",
    "begin",
    "advance",
    "refresh",
    "sm_counts",
    "suit_counts",
    "layout_word",
)

_FIELDS = {
    "Env": "b specs mask g_last cube_conv",
    "B": """rng s cx cfg turn phase winner host first acting stepno depth protect aided prio spd
         must ign_up ign_dn inv_up inv_dn pk le st hu xd heal_amt heal_block deny hl_tgt sg_tgt
         dirty out_n ticked ending swapty ev ev2 mk_lock mk_seal mk_free mk_slot st_conv dot hold
         held sh_broken no_act potion res_v res_k st_ign st_pierce sh_merge steps""",
    "Side": """pet fx nfx n act expel mask bmask shield cover kind arg chose acted hit switched
            cat last_cat atk_taken atk_dealt pink_taken true_taken fix_taken fix_last atk_last
            atk_who st_in st_out killed died st_try st_late st_carry kings pierce snap v deaths
            prev mirror ghost banish mute_def sh_off suit title emask eq item in_turn pot
            pot_seen pot_n sh_lost cv_lost sh_last cv_last""",
    "Pet": """id def sm type type0 dead gone seen hpmax0 hpmax hp st sk pp ppmax used sk_seen
            stage status stmask r_crit r_fix r_pct r_ctl r_weak r_all r_fix0 r_pct0 rs_id rs_v
            gem tz tz_st trait trait_lv tr_off tr_sure enters revived fresh tag v w""",
    "Timed": "eid key turns cnt fl who src _p a",
    "Snap": "hp pp stage st",
    "Use": """sk atk def slot cat type power hits prio0 on invalid hit fx_off no_atk dodge
           must_hit must_crit no_crit crit ign_imm ign_shield ign_cap ign_down blocked extra
           acted_first immune_hit helm forced no_tough varied pow_x crit_src ign_block no_pp
           def0 down_max crit16 crit_add crit_dmg def_cut hit_mul pow_add eff stab roll had_up
           soft_hit hp_def atk_val def_val dmg dealt base floor up down up0 v""",
    "Cfg": "mode max_turn allow_pass det full_info crit_res_def st_min st_max items pots flee",
    "Spec": """pet sk stat r_crit r_fix r_pct r_ctl r_weak r_all trait trait_lv adv suit title
           gem rs tz kings""",
    "TypeDef": "id a b",
    "SkillDef": "id cat type power pp acc must prio crit16 hits e0 ne",
    "PetDef": "id type stat sk sm sm_adv stat_adv sk_adv gender",
    "EffUse": "eid n off",
    "EffDef": "use miss uh uhm on hm",
    "SmDef": "fn hm bench dead",
    "EqDef": "fn hm dead",
    "CntF": "slot op arg div name",
}
_TABLES = {
    "SM": "SM",
    "EFF": "EFF",
    "EQ": "EQ",
    "SK": "data::SKD",
    "PD": "data::PETD",
    "TYPE": "data::TYPES",
    "EU": "data::EFFU",
    "ARG": "data::ARGP",
    "TMUL": "data::TMUL",
    "SKH": "SKH",
}


def _layout_fields():
    for kind, names in _FIELDS.items():
        yield kind, "sizeof", f"sizeof({kind})"
        for name in names.split():
            yield kind, name, f"__builtin_offsetof({kind}, {name})"
    for key, name in _TABLES.items():
        yield key, "addr", f"(int){name}"
        yield key, "count", f"sizeof({name}) / sizeof({name}[0])"


def _layout_cpp():
    words = ",\n".join(f"(int)({expr})" for _, _, expr in _layout_fields())
    return f"""
static const int offsets[] = {{ {words} }};
extern "C" int layout_word(int i) {{ return offsets[i]; }}
"""


def layout(instance, store):
    """Read JSON-compatible field byte offsets, structure sizes and static table locations."""
    read = instance.exports(store)["layout_word"]
    result = {}
    for i, (kind, name, _) in enumerate(_layout_fields()):
        result.setdefault(kind, {})[name] = read(store, i)
    return result


def _source(unit, extra_source):
    # Keep upstream read-only. Supply generated includes from the selected data snapshot.
    text = unit.read_text().replace('"../gen/', '"')
    if unit.name == "core.cpp":
        text = re.sub(
            r"^thread_local FILE\* g_trace.*$|^void trace_\(.*$", "", text, flags=re.MULTILINE
        )
        text = re.sub(
            r"^void reg_once\(.*$",
            "void reg_once(const void* old, const char*, int) { if (old) __builtin_trap(); }",
            text,
            flags=re.MULTILINE,
        )
        text += _ABI + _layout_cpp() + "\n" + extra_source
    if unit.name == "fx_ir.cpp":
        text = text.replace("thread_local i32 g_last;", "static auto& g_last = ::env.g_last;")
    if unit.name == "fx_j1.cpp":
        text = text.replace(
            "thread_local bool cube_conv = false;", "static auto& cube_conv = ::env.cube_conv;"
        )
    if "thread_local" in text:
        raise ValueError(f"Unmapped lane-local storage in {unit.name}")
    return text


def _zig():
    import ziglang

    return Path(ziglang.__file__).parent / "zig"


def build(src, gen, out, *, zig=None, jobs=4, extra_source="", extra_exports=()):
    """Build the freestanding module with the project's ziglang compiler package."""
    src, gen, out = (Path(x).resolve() for x in (src, gen, out))
    zig = zig or _zig()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="openseer-frontend-") as folder:
        work = Path(folder)
        (work / "std.h").write_text(_STD)
        (work / "env.h").write_text(_ENV)
        for name in (
            "algorithm",
            "array",
            "cstdint",
            "cstdio",
            "cstring",
            "cstdarg",
            "initializer_list",
            "vector",
        ):
            (work / name).write_text('#include "std.h"\n')
        flags = [
            zig,
            "c++",
            "-target",
            "wasm32-freestanding",
            "-nostdlib",
            "-nostdinc++",
            "-ffreestanding",
            "-std=c++20",
            "-O2",
            "-g0",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-threadsafe-statics",
            "-mbulk-memory",
            "-mno-simd128",
            "-mno-multivalue",
            "-mno-nontrapping-fptoint",
            "-mno-sign-ext",
            "-mno-extended-const",
            "-I",
            work,
            "-I",
            src,
            "-I",
            gen,
            "-include",
            work / "env.h",
        ]
        units = sorted(x for x in src.glob("*.cpp") if x.name != "capi.cpp")

        def compile_one(unit):
            cpp = work / unit.name
            cpp.write_text(_source(unit, extra_source))
            obj = cpp.with_suffix(".o")
            subprocess.run([*flags, "-c", cpp, "-o", obj], cwd=work, check=True)
            return obj

        with ThreadPoolExecutor(max_workers=jobs) as threads:
            objects = list(threads.map(compile_one, units))
        subprocess.run(
            [
                zig,
                "wasm-ld",
                "--no-entry",
                "--export-memory",
                "--export-table",
                "--stack-first",
                "-z",
                "stack-size=65536",
                *(f"--export={x}" for x in (*_EXPORTS, *extra_exports)),
                *objects,
                "-o",
                out,
            ],
            cwd=work,
            check=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("gen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    build(args.src, args.gen, args.out, jobs=args.jobs)


if __name__ == "__main__":
    main()
