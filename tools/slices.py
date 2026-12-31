"""Less memory for an AI model: the same operations and the same answer, but the parts with the largest tables are worked out in slices.
Used by export_depth.py. Needs the package onnx.
"""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def sliced(g, first: str, last: str, axis: int, size: int, step: int) -> None:
    """Everything that leads from the value `first` to the value `last`, for `step` of the `size` rows of `first` at a time. The rows must not
    depend on each other in between, and be rows of `last` too."""
    all_of_it, after, need, body = list(g.node), {first}, {last}, []
    for n in all_of_it:
        if after & set(n.input):
            after |= set(n.output)
    for n in reversed(all_of_it):
        if need & (after - {first}) & set(n.output):
            need |= set(n.input)
            body.insert(0, n)
    inner, mine = {o for n in body for o in n.output}, {id(n) for n in body}
    assert body and not any(i in inner - {last} for n in all_of_it if id(n) not in mine for i in n.input), "something else needs a value from in between"

    def const(name, v, kind=np.int64):
        g.initializer.append(numpy_helper.from_array(np.array(v, kind), f"{last}/{name}"))
        return f"{last}/{name}"

    out, parts = [], []

    def add(kind, inputs, name, **how):
        out.append(helper.make_node(kind, inputs, [f"{last}/{name}"], name=f"{last}/{name}", **how))
        return f"{last}/{name}"

    along, nothing = const("axis", [axis]), const("nothing", 0, np.float32)
    for c, start in enumerate(range(0, size, step)):
        at = const(f"from{c}", [start])
        if parts:  # wait for the slice before (its answer times 0): else the runtime starts them all at once and keeps them all in memory
            zero = add("Mul", [add("ReduceMax", [parts[-1]], f"max{c}", keepdims=0), nothing], f"zero{c}")
            at = add("Add", [at, add("Cast", [zero], f"int{c}", to=TensorProto.INT64)], f"at{c}")
        new = {o: f"{o}/{c}" for o in inner} | {first: add("Slice", [first, at, const(f"to{c}", [start + step]), along], f"rows{c}")}
        for n in body:
            m = onnx.NodeProto()
            m.CopyFrom(n)
            m.name = f"{n.name}/{c}"
            m.input[:], m.output[:] = [new.get(i, i) for i in n.input], [new[o] for o in n.output]
            out.append(m)
        parts.append(new[last])
    out.append(helper.make_node("Concat", parts, [last], axis=axis, name=f"{last}/join"))
    nodes = [m for n in all_of_it for m in (out if n is body[-1] else [] if id(n) in mine else [n])]
    del g.node[:]
    g.node.extend(nodes)


def attention(g, softmax: str, spots: int, step: int = 256) -> None:
    """Every spot is compared with every other: tables of 240 MB, held twice."""
    maker = {o: n for n in g.node for o in n.output}
    table = next(n for n in g.node if n.name == softmax)
    mix = next(n for n in g.node if table.output[0] in n.input)
    sliced(g, maker[table.input[0]].input[0], mix.output[0], -2, spots, step)
