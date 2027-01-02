"""Smoke tests of the jax-gcm backend behind the torch interface.

  carry     which physics-carry leaves a later step can read, from the step's
            own jaxpr; must equal jcm_model.CARRY_KEYS
  rollout   `advance` (packed state, 6 h per bridge crossing) against a plain
            jcm loop that keeps the whole carry, over 12 h
  forecast  z500 / t850 errors against ERA5 at t0 and every 24 h
  gradient  reverse-mode gradient of a 6 h (or STEPS x 6 h) energy-like cost
            against central differences along the forecast's own 6 h change,
            all control families together and one at a time

  sbatch slurm/run_jcm.sh backends/jcm/smoke_test_jcm.py TEST [T0] [STEPS]

JCM_DEVICE=cpu runs on a CPU node (6 h forward ~1 min, gradient ~10 min on 48
cores). ERA5 paths: JCM_ERA5_LEVELS, JCM_ERA5_SURFACE. JCM_H2O_HOLD: the
model's radiation_h2o_hold.
"""

import datetime
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))]
import jcm_model  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DEVICE = os.environ.get("JCM_DEVICE", "cuda")
ERA5 = "/scratch4/BMC/gsienkf/Sergey.Frolov/era5_o96_37lev/chunks/"
LEVELS = os.environ.get("JCM_ERA5_LEVELS", ERA5 + "era5-o96-37lev-2024-01-01T00-2026-12-05T18-s4.zarr")
SURFACE = os.environ.get("JCM_ERA5_SURFACE", ERA5 + "era5-o96-v8ext-2024-01-01T00-2026-12-05T18.zarr")


def jaxpr_dependence(jaxpr, inputs):
    """Bit masks of the inputs each output depends on, through nested calls,
    scans and conditionals (loops to a fixed point)."""
    literal = jax.extend.core.Literal
    memo = {}
    inner = lambda j: getattr(j, "jaxpr", j)

    def run(jx, masks):
        key = (id(jx), tuple(masks))
        if key in memo:
            return memo[key]
        env = dict(zip(jx.invars, masks))
        read = lambda v: 0 if isinstance(v, literal) else env.get(v, 0)

        def fixed_point(body, carry):
            while True:
                out = body(carry)
                new = [a | b for a, b in zip(carry, out)]
                if new == carry:
                    return carry, out
                carry = new

        for eqn in jx.eqns:
            i, name, params = [read(v) for v in eqn.invars], eqn.primitive.name, eqn.params
            if name == "cond":
                branches = [run(inner(b), i[1:]) for b in params["branches"]]
                out = [i[0] | int(np.bitwise_or.reduce(np.array(o, dtype=object))) for o in zip(*branches)]
            elif name == "scan":
                const, start, xs = (list(part) for part in params["ft_in"].update(i).unpack())
                assert len(const) + len(start) + len(xs) == len(i), "scan layout"
                carry, o = fixed_point(lambda c, const=const, xs=xs: run(inner(params["jaxpr"]), const + c + xs), start)
                out = carry + o[len(carry):]
            elif name == "while":
                a, b = params["cond_nconsts"], params["body_nconsts"]

                def body(c):
                    test = run(inner(params["cond_jaxpr"]), i[:a] + c)[0]
                    return [v | test for v in run(inner(params["body_jaxpr"]), i[a:a + b] + c)]

                out, _ = fixed_point(body, i[a + b:])
            else:
                sub = next((inner(params[k]) for k in ("jaxpr", "call_jaxpr", "fun_jaxpr") if params.get(k) is not None),
                           None)
                if sub is not None and len(sub.invars) == len(i):
                    out = run(sub, i)
                else:
                    every = 0
                    for m in i:
                        every |= m
                    out = [every] * len(eqn.outvars)
            env.update(zip(eqn.outvars, out))
        memo[key] = [read(v) for v in jx.outvars]
        return memo[key]

    return run(jaxpr, inputs)


def test_carry(model, t0, steps):
    del steps
    m = model._model
    state, carry = m.bootstrap_state(None)
    x, state_tree = jax.tree.flatten(state)
    with_path, carry_tree = jax.tree_util.tree_flatten_with_path(carry)
    names, c = [jax.tree_util.keystr(p) for p, _ in with_path], [jnp.asarray(v) for _, v in with_path]
    k = model._constants(t0)
    first = jax.tree.map(lambda a: a[0], k["when"])

    def step(x, c):
        forcing = k["forcing"].copy(sea_surface_temperature=k["sst"], sice_am=k["sic"])
        y, d = m.step_function(forcing)(jax.tree.unflatten(state_tree, x), jax.tree.unflatten(carry_tree, c),
                                        model._DateData(*first, float(model._dt)))
        return jax.tree.leaves(y), jax.tree.leaves(d)

    jaxpr = jax.make_jaxpr(step)(x, c).jaxpr
    masks = jaxpr_dependence(jaxpr, [1 << i for i in range(len(x) + len(c))])
    needed = 0
    for mask in masks[:len(x)]:
        needed |= mask
    while True:
        new = needed
        for j in range(len(c)):
            if needed >> (len(x) + j) & 1:
                new |= masks[len(x) + j]
        if new == needed:
            break
        needed = new
    found = [n for j, n in enumerate(names) if needed >> (len(x) + j) & 1]
    size = sum(c[names.index(n)].nbytes for n in found) / 2**20
    print(f"{len(found)} of {len(c)} carry leaves are read by a later step ({size:.1f} MiB of "
          f"{sum(v.nbytes for v in c) / 2**20:.0f})")
    for n in found:
        print(f"    {n!r},  # {c[names.index(n)].shape} {c[names.index(n)].dtype}")
    lost, extra = set(found) - set(jcm_model.CARRY_KEYS), set(jcm_model.CARRY_KEYS) - set(found)
    if lost:
        raise SystemExit(f"FAIL: CARRY_KEYS lacks {sorted(lost)}")
    print(f"PASS: CARRY_KEYS covers them{f' (not needed: {sorted(extra)})' if extra else ''}")


def initial(model, t0):
    t = time.time()
    state = model.prepare_initial_state(model.read_inputs(t0), t0)
    print(f"initial state {t0}: {time.time() - t:.1f} s, packed {tuple(state.state.shape)}, "
          f"control {model.latent_shape}", flush=True)
    return state


def test_rollout(model, t0, steps):
    """1. The packing is exact: a plain jcm step from the packed-and-unpacked
    state and carry equals the step from the originals, bit for bit, at every
    step of `steps` x 6 h. 2. `advance` drifts from the plain loop no more
    than plain jcm does from an initial temperature changed by float32
    rounding (clouds amplify rounding: tens of percent of their change in
    12 h, so a fixed tolerance would say nothing)."""
    from jcm.physics_interface import PhysicsState
    s = s0 = initial(model, t0)
    with torch.no_grad():
        for n in range(steps):
            t = time.time()
            s = model.advance(s)
            s.state.sum().item()
            print(f"6 h step {n + 1}: {time.time() - t:.1f} s", flush=True)
    m, d = model._model, {k: jnp.asarray(v) for k, v in model.read_inputs(t0).items()}
    signs = np.random.default_rng(0).choice([-1.0, 1.0], d["t"].shape)

    def start(factor):
        return m.bootstrap_state(PhysicsState(
            u_wind=d["u"], v_wind=d["v"], temperature=d["t"] * factor, specific_humidity=d["q"],
            geopotential=d["z"], normalized_surface_pressure=d["ps"] / model._p0))

    @jax.jit
    def step(k, x, c, when):
        forcing = k["forcing"].copy(sea_surface_temperature=k["sst"], sice_am=k["sic"])
        return m.step_function(forcing)(x, c, model._DateData(*when, float(model._dt)))

    @jax.jit
    def through_packing(k, x, c, when):
        packed = model._pack(x, c)
        return step(k, model._unpack_state(packed), model._unpack_carry(packed), when)

    (x, c), (x2, c2) = start(1.0), start(jnp.asarray(1 + 6e-8 * signs, jnp.float32))
    unequal = 0
    for block in range(steps):
        k = model._constants(t0 + block * model.timestep)
        for i in range(model._nsub):
            when = jax.tree.map(lambda a: a[i], k["when"])
            via = model._pack_jit(*through_packing(k, x, c, when))
            x, c = step(k, x, c, when)
            unequal += not bool(jnp.array_equal(via, model._pack_jit(x, c)))
            x2, c2 = step(k, x2, c2, when)
    ref, rounding = (jax_to_torch(model._pack_jit(*z)).to(model.device) for z in ((x, c), (x2, c2)))
    print(f"steps changed by packing: {unequal} of {steps * model._nsub}")
    bad = unequal > 0
    print(f"drift from plain jcm / {6 * steps} h change:  advance   rounding of the initial T")
    for name, ch in model._channels.items():
        change = max((ref[ch] - s0.state[0, ch]).norm().item(), 1e-30)
        ours, floor = ((y[ch] - ref[ch]).norm().item() / change for y in (s.state[0], rounding))
        bad |= ours > 2 * floor
        print(f"  {name:24s} {ours:.2e}   {floor:.2e}")
    print("FAIL" if bad else "PASS")


def jax_to_torch(x):
    return torch.from_dlpack(jax.block_until_ready(x))


def test_forecast(model, t0, steps):
    s, w = initial(model, t0), torch.as_tensor(model.area_weights, device=model.device)
    for n in range(0, steps + 1):
        if n:
            t = time.time()
            with torch.no_grad():
                s = model.advance(s)
        if n % 4:
            continue
        d, line = model.decode_state(s), f"+{6 * n:3d} h"
        for name, level, scale, unit in (("z", 500, 1 / jcm_model.GRAV, "m"), ("t", 850, 1.0, "K")):
            y = model._era5.pressure_level(model._ic.np_datetime(s.date), name, level)
            y = torch.as_tensor(y.T.reshape(-1).copy(), device=model.device)
            ok = d["sp"] > level * 100
            e = (d[name][int(np.argmin(np.abs(model._plevs - level)))] - y) * scale
            mean = lambda f: float((w * ok * f).sum() / (w * ok).sum())
            line += f"  {name}{level} rms {mean(e ** 2) ** 0.5:.2f} bias {mean(e):+.2f} {unit}"
        print(line + (f"  ({time.time() - t:.1f} s per 6 h)" if n else ""), flush=True)


def test_gradient(model, t0, steps):
    s0 = initial(model, t0)
    w = torch.as_tensor(model.area_weights, dtype=torch.float32, device=model.device)
    only = ["eastward_wind", "northward_wind", "air_temperature", "hybrid_specific_humidity"]
    with torch.no_grad():
        ref = model.decode_state(s0, only=only)
        change = (model.advance(s0).state - s0.state)[0]
    own = model.latent_from_state_diff(change)

    def cost(increment):
        d = model.decode_state(model.advance(s0, steps=steps, latent_increment=increment), only=only)
        j = sum((((d[k] - ref[k]) * f) ** 2 * w).mean() for k, f in zip(only, (1, 1, 1, 1e3)))
        return 0.5 * (j + (((d["sp"] - ref["sp"]) / 100) ** 2 * w).mean())

    x = torch.zeros(model.latent_shape, device=model.device, requires_grad=True)
    for label in ("compile +", "second"):
        x.grad = None
        t = time.time()
        j = cost(x)
        j.backward()
        x.grad.sum().item()
        print(f"{label} forward and backward {steps} x 6 h: {time.time() - t:.1f} s; J {j.item():.4f}; "
              f"finite {bool(torch.isfinite(x.grad).all())}", flush=True)
        if DEVICE == "cpu":
            break
    if DEVICE != "cpu":
        print(f"peak memory: jax {jax.devices()[0].memory_stats()['peak_bytes_in_use'] / 2**30:.1f} GiB, "
              f"torch {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    g = x.grad.double()
    directions = {"all families": own}
    for family in jcm_model.CHANNEL_FAMILIES:
        directions[family] = torch.zeros_like(own)
        directions[family][model.resolve_columns(family)] = own[model.resolve_columns(family)]
    bad = False
    for name, d in directions.items():
        adjoint, line = float((g * d.double()).sum()), ""
        for eps in (0.1, 0.03):
            with torch.no_grad():
                fd = (cost(eps * d).item() - cost(-eps * d).item()) / (2 * eps)
            line += f"  eps {eps}: {fd:+.4f}"
        bad |= name == "all families" and abs(adjoint / fd - 1) > 0.1
        print(f"  {name:26s} gradient {adjoint:+.4f}  difference{line}", flush=True)
    print("FAIL: gradient off by more than 10 % along the forecast's own change" if bad else "PASS")


if __name__ == "__main__":
    tests = {"carry": (test_carry, 0), "rollout": (test_rollout, 2), "forecast": (test_forecast, 8),
             "gradient": (test_gradient, 1)}
    test, default = tests[sys.argv[1]]
    start = datetime.datetime.strptime(sys.argv[2] if len(sys.argv) > 2 else "2025-11-29T00", "%Y-%m-%dT%H")
    test(jcm_model.JCMModel(LEVELS, SURFACE, device=DEVICE,
                          radiation_h2o_hold=os.environ.get("JCM_H2O_HOLD")), start,
         int(sys.argv[3]) if len(sys.argv) > 3 else default)
