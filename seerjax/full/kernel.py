"""JAX Mosaic CUDA lowering for the indexed rule graph.

One CUDA thread owns a lane. Narrow fields are packed in the battle record.
Immutable lookup tables and dynamic match data use disjoint address ranges.
Function locals and branch joins have preassigned slots in a per-lane frame.
"""

import jax
import jax.numpy as jnp

# Private byte-addressed scratch, 64-bit value slots, then saved continuations.
SLOTS = 4096
DEPTH = 512
MAX_NODES = 4_000_000


def _arithmetic(name):
    """Typed operations on bit-pattern slots. Writes normalize 32-bit values."""
    special = {
        "mov": "mov.b64 z, x;",
        "wrap": "mov.b32 r, a;",
        "utol": "mov.b32 r, a;",
        "itol": "cvt.s64.s32 z, a;",
        "literal": "mov.b64 z, {imm,aux};",
        "select": """mad.wide.u32 ptr,imm,8,fp; ld.global.u64 t,[ptr];
                    setp.ne.u64 p,t,0; selp.b64 z,x,y,p;""",
        "getsp": "mov.u32 r, sp;",
        "fadd": "add.rn.f32 r,a,b;",
        "fsub": "sub.rn.f32 r,a,b;",
        "fmul": "mul.rn.f32 r,a,b;",
        "fdiv": "div.rn.f32 r,a,b;",
        "fabs": "abs.f32 r,a;",
        "dadd": "add.rn.f64 z,x,y;",
        "dmul": "mul.rn.f64 z,x,y;",
        "ddiv": "div.rn.f64 z,x,y;",
        "dabs": "abs.f64 z,x;",
        "itof": "cvt.rn.f32.s32 r,a;",
        "utof": "cvt.rn.f32.u32 r,a;",
        "ultof": "cvt.rn.f32.u64 r,x;",
        "ftoi": "cvt.rzi.s32.f32 r,a;",
        "itod": "cvt.rn.f64.s32 z,a;",
        "ftod": "cvt.f64.f32 z,a;",
        "dtoi": "cvt.rzi.s32.f64 r,x;",
    }
    if name in special:
        body = special[name]
        return body + (" bra put32;" if " r," in body else " bra put;")
    kind, op = name[0], name[1:]
    wide = kind in ("l", "d")
    bits = 64 if wide else 32
    dest, left, right = ("z", "x", "y") if wide else ("r", "a", "b")
    end = "bra put;" if wide else "bra put32;"
    unsigned = op.endswith("u")
    op = op.removesuffix("u")
    dtype = ("f" if kind in ("f", "d") else "u" if unsigned else "s") + str(bits)
    if op in ("lt", "le", "ge", "gt", "eq", "ne", "zero"):
        if op == "zero":
            right = "0"
            op = "eq"
        if op == "ne" and kind in ("f", "d"):
            op = "neu"
        return f"setp.{op}.{dtype} p,{left},{right}; selp.u32 r,1,0,p; bra put32;"
    if op == "pop":
        return f"popc.b{bits} r,{left}; bra put32;"
    if op == "ctz":
        return f"brev.b{bits} {dest},{left}; clz.b{bits} r,{dest}; bra put32;"
    if op in ("shl", "shr", "rotl"):
        shift = f"and.b32 tmp,b,{bits - 1};"
        if op == "rotl":
            return f"""{shift} shl.b{bits} {dest},{left},tmp;
                sub.u32 tmp,{bits},tmp; shr.u{bits} {right},{left},tmp;
                or.b{bits} {dest},{dest},{right}; {end}"""
        ins = f"shl.b{bits}" if op == "shl" else f"shr.{dtype}"
        return f"{shift} {ins} {dest},{left},tmp; {end}"
    if op in ("and", "or", "xor"):
        dtype = f"b{bits}"
    elif op == "mul":
        op = "mul.lo"
    elif op not in ("add", "sub", "rem", "div"):
        raise ValueError(f"Missing GPU operation {name}")
    return f"{op}.{dtype} {dest},{left},{right}; {end}"


def _address(meta, addr, ptr, write=False, width=1):
    """Translate a bounded field reference to its per-lane or read-only base."""
    base, size = meta["addr_env"], meta["size_env"]
    stack = meta["stack"]
    total = meta["constants"]["shape"][0] * 4
    text = f"""
        sub.u32 offset,{addr},{base};
        setp.le.u32 priv,offset,{size - width};
        setp.le.u32 temp,{addr},{stack - width};
        or.pred ok,priv,temp;
    """
    if write:
        text += "@!ok bra badwrite;"
    else:
        text += f"""
        setp.gt.u32 p,{addr},{total - width}; @p bra badread;
        """
    return (
        text
        + f"""
        selp.u64 {ptr},scratch,rom,temp;
        selp.u64 {ptr},lane,{ptr},priv;
        selp.u32 offset,offset,{addr},priv;
        cvt.u64.u32 dx,offset; add.u64 {ptr},{ptr},dx;
    """
    )


def _field(name, meta):
    store = name.startswith("write")
    tail = name[5:] if store else name[4:]
    bits = int(tail.rstrip("sl"))
    width = bits // 8
    setup = "add.u32 a,a,imm;" + _address(meta, "a", "ptr", store, width)
    # C++ aggregate copies can legally touch unaligned addresses. A packed
    # read or write must stay byte-exact even when it straddles two words.
    reg = "z" if bits == 64 else "r"
    src = "y" if bits == 64 else "b"
    fast = f"st.global.u{bits} [ptr],{src};" if store else f"ld.global.u{bits} {reg},[ptr];"
    if width > 1:
        slow = []
        for k in range(width):
            if store:
                slow.append(f"shr.u64 t,y,{k * 8}; cvt.u32.u64 tmp,t; st.global.u8 [ptr+{k}],tmp;")
            else:
                slow.append(
                    f"ld.global.u8 tmp,[ptr+{k}]; cvt.u64.u32 t,tmp; shl.b64 t,t,{k * 8}; or.b64 z,z,t;"
                )
        if not store:
            slow.insert(0, "mov.b64 z,0;")
            if bits != 64:
                slow.append("cvt.u32.u64 r,z;")
        fast = f"""
            and.b32 tmp,a,{width - 1}; setp.ne.u32 p,tmp,0;
            @p bra unaligned_{name}; {fast} bra after_{name};
            unaligned_{name}: {" ".join(slow)}
            after_{name}:
        """
    if store:
        return setup + fast + " bra next;"
    if "s" in tail:
        fast += f" cvt.s32.s{bits} r,r;" if bits < 32 else ""
    if tail.endswith("l"):
        fast += " cvt.s64.s32 z,r;"
    return setup + fast + (" bra put;" if bits == 64 or tail.endswith("l") else " bra put32;")


def _bulk(name, meta):
    # Explicit length guard, followed by naturally aligned word copies.
    src = _address(meta, "b", "src") if name == "copy" else ""
    read = "ld.global.u8 tmp,[src]; add.u64 src,src,1;" if src else "mov.u32 tmp,b;"
    word = "ld.global.u32 tmp,[src]; add.u64 src,src,4;" if src else "mul.lo.u32 tmp,b,16843009;"
    return f"""
        mad.wide.u32 ptr,imm,8,fp; ld.global.u32 count,[ptr];
        setp.eq.u32 p,count,0; @p bra next;
        add.u32 tmp,a,count; setp.lt.u32 p,tmp,a; @p bra badwrite;
        sub.u32 tmp,tmp,1; {_address(meta, "tmp", "ptr", True)}
        {_address(meta, "a", "ptr", True)}
        {src}
        {"add.u32 tmp,b,count; setp.gt.u32 p,tmp," + str(meta["constants"]["shape"][0] * 4) + "; @p bra badread;" if src else "and.b32 b,b,255;"}
        {"or.b32 tmp,a,b;" if src else "mov.b32 tmp,a;"}
        and.b32 tmp,tmp,3; setp.ne.u32 p,tmp,0; @p bra byte_{name};
        long_{name}:
        setp.lt.u32 p,count,4; @p bra byte_{name};
        {word} st.global.u32 [ptr],tmp;
        add.u64 ptr,ptr,4; sub.u32 count,count,4; bra long_{name};
        byte_{name}:
        setp.eq.u32 p,count,0; @p bra next;
        {read} st.global.u8 [ptr],tmp;
        add.u64 ptr,ptr,1; sub.u32 count,count,1; bra byte_{name};
    """


def _assembly(meta, batch):
    stack = meta["stack"]
    limit = stack + SLOTS * 8
    stride = limit + DEPTH * 16
    entry = meta["entry"]
    ops = meta["operations"]
    assert len(ops) < 256
    flow = {
        "trap": "bra fault;",
        "finish": "bra done;",
        "return": """
            setp.eq.u32 p,depth,0; @p bra returned;
            setp.ne.u32 p,ib,0; @p st.global.u64 [fp],x;
            sub.u32 depth,depth,1;
            mad.wide.u32 ptr,depth,16,continuations;
            ld.global.v2.u64 {fp,t},[ptr];
            cvt.u32.u64 pc,t; bra next;
            returned: setp.ne.u32 p,ib,0; @p mov.b32 accepted,a; bra done;
        """,
        "getsp": "mov.u32 r,sp; bra put32;",
        "setsp": f"setp.gt.u32 p,a,{stack}; @p bra overflow; mov.u32 sp,a; bra next;",
        "clear": """
            clear_slots: mad.wide.u32 ptr,ia,8,fp; mov.u64 z,0; st.global.u64 [ptr],z;
            add.u32 ia,ia,1; setp.lt.u32 p,ia,ib; @p bra clear_slots; bra next;
        """,
        "unless": "setp.eq.u32 p,a,0; @p mov.u32 pc,imm; bra next;",
        "when": "setp.eq.u32 p,a,0; @p bra next; bra join;",
        "jump": "bra join;",
        "switch": """min.u32 a,a,aux; add.u32 a,a,imm;
            mad.wide.u32 ptr,a,8,branches; ld.global.v2.u32 {imm,aux},[ptr]; bra join;""",
        "call": "bra enter;",
        "invoke": f"""setp.ge.u32 p,a,{meta["targets"]["shape"][0]}; @p bra fault;
            mad.wide.u32 ptr,a,4,targets; ld.global.u32 imm,[ptr]; bra enter;""",
    }
    cases = []
    for op in ops:
        if op in flow:
            text = flow[op]
        elif op in ("copy", "fill"):
            text = _bulk(op, meta)
        elif op.startswith(("read", "write")):
            text = _field(op, meta)
        else:
            text = _arithmetic(op)
        cases.append(f"op_{op}: {text}")
    n = meta["size_env"]
    return (
        f"""{{
    .reg .b64 nodes,branches,targets,rom,old,command,lane,flags,scratch,ptr,src,dx;
    .reg .b64 fp,continuations,x,y,z,t,st;
    .reg .b32 tid,tmp,i,op,ia,ib,id,imm,aux,unused,a,b,r,count,offset,pc,sp,depth,accepted,budget;
    .reg .pred p,priv,temp,ok;
    mov.u32 tid,%ctaid.x; mov.u32 tmp,%ntid.x; mov.u32 i,%tid.x; mad.lo.u32 tid,tid,tmp,i;
    setp.ge.u32 p,tid,{batch}; @p bra exit_rule;
    mov.u64 nodes,$0; mov.u64 branches,$1; mov.u64 targets,$2; mov.u64 rom,$3;
    mad.wide.u32 old,tid,{n},$4;
    mad.wide.u32 command,tid,44,$5;
    mad.wide.u32 lane,tid,{n},$6;
    mad.wide.u32 flags,tid,4,$7;
    mad.wide.u32 scratch,tid,{stride},$8;
    add.u64 fp,scratch,{stack}; add.u64 continuations,scratch,{limit};
    mov.u32 accepted,1;
    mov.u32 sp,{stack}; mov.u32 depth,0; mov.u32 budget,{MAX_NODES};
    mov.u32 i,0;
    clone_data:
        mad.wide.u32 ptr,i,8,old; ld.global.u64 t,[ptr];
        mad.wide.u32 ptr,i,8,lane; st.global.u64 [ptr],t;
        add.u32 i,i,1; setp.lt.u32 p,i,{n // 8}; @p bra clone_data;
    ld.global.u32 tmp,[command];
    setp.eq.u32 p,tmp,0; @p bra done;
    setp.gt.u32 p,tmp,3; @p bra fault;
    mov.u32 pc,{entry["begin"]};
    setp.eq.u32 p,tmp,2; @p mov.u32 pc,{entry["advance"]};
    setp.eq.u32 p,tmp,3; @p mov.u32 pc,{entry["refresh"]};
    mov.u32 i,0;
    args:
        mad.wide.u32 ptr,i,4,command; ld.global.u32 tmp,[ptr+4];
        mad.wide.u32 ptr,i,8,fp; cvt.u64.u32 t,tmp; st.global.u64 [ptr],t;
        add.u32 i,i,1; setp.lt.u32 p,i,10; @p bra args;
    next:
        sub.u32 budget,budget,1; setp.eq.u32 p,budget,0; @p bra timeout;
        mad.wide.u32 ptr,pc,16,nodes;
        ld.global.v4.u32 {{op,imm,aux,unused}},[ptr]; add.u32 pc,pc,1;
        bfe.u32 ia,op,8,8; bfe.u32 ib,op,16,8; shr.u32 id,op,24; and.b32 op,op,255;
        mad.wide.u32 ptr,ia,8,fp; ld.global.u64 x,[ptr];
        mad.wide.u32 src,ib,8,fp; ld.global.u64 y,[src];
        mad.wide.u32 st,id,8,fp;
        cvt.u32.u64 a,x; cvt.u32.u64 b,y;
        dispatch: .branchtargets {",".join("op_" + op for op in ops)};
        brx.idx op,dispatch;
    {" ".join(cases)}
    enter:
        setp.ge.u32 p,depth,{DEPTH}; @p bra overflow;
        add.u64 t,st,{meta["max_frame"] * 8};
        setp.gt.u64 p,t,continuations; @p bra overflow;
        mad.wide.u32 ptr,depth,16,continuations;
        cvt.u64.u32 t,pc; st.global.v2.u64 [ptr],{{fp,t}};
        add.u32 depth,depth,1; mov.u64 fp,st; mov.u32 pc,imm; bra next;
    join:
        mov.u32 pc,imm; setp.eq.u32 p,aux,0; @p bra next;
        bfe.u32 tmp,aux,16,8; mad.wide.u32 ptr,tmp,8,fp; ld.global.u64 z,[ptr];
        and.b32 tmp,aux,255; mad.wide.u32 st,tmp,8,fp; bra put;
    put32: cvt.u64.u32 z,r;
    put: st.global.u64 [st],z; bra next;
    timeout: mov.s32 accepted,-1; bra done;
    overflow: mov.s32 accepted,-2; bra done;
    fault: mov.s32 accepted,-3; bra done;
    badread: mov.s32 accepted,-4; bra done;
    badwrite: mov.s32 accepted,-5;
    done: st.global.u32 [flags],accepted;
    exit_rule:
    }}""",
        stride,
    )


def compile_rules(meta, batch):
    """Generate a device-only JAX primitive. No host callbacks or external runtime."""
    from jax.experimental.mosaic import gpu
    from jax.experimental.mosaic.gpu.utils import memref_ptr
    from jax.interpreters import mlir
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import llvm

    ptx, stride = _assembly(meta, batch)

    def body(ctx, *refs):
        buffers = refs[:-1]
        i64 = ir.IntegerType.get_signless(64)
        args = [llvm.ptrtoint(i64, memref_ptr(x)) for x in buffers]
        llvm.inline_asm(None, args, ptx, ",".join(["l"] * len(args)), has_side_effects=True)

    shape = jax.ShapeDtypeStruct
    state = shape((batch, meta["size_env"] // 4), jnp.uint32)
    tables = tuple(
        shape(tuple(meta[name]["shape"]), jnp.uint32)
        for name in ("nodes", "branches", "targets", "constants")
    )
    inputs = (*tables, state, shape((batch, 11), jnp.int32))
    outputs = (state, shape((batch,), jnp.int32), shape((batch, stride // 4), jnp.uint32))
    with mlir.make_ir_context(), ir.Location.unknown():
        return gpu.as_gpu_kernel(
            body,
            ((batch + 127) // 128, 1, 1),
            (128, 1, 1),
            inputs,
            outputs,
            (),
            module_name="openseer_rules",
        )
