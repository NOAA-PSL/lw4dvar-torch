"""`checkpoint_level_loops` (backends/jcm/jcm_model.py): it changes how jcm's level loops are differentiated, never what they compute.
Needs jax only, not jcm: the loop runs in a module that is named like one of jcm's."""
import os
import sys
import types

import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [p for p in (ROOT, os.path.join(ROOT, 'src'), os.path.join(ROOT, 'backends', 'jcm')) if p not in sys.path]
import jcm_model  # noqa: E402

SOURCE = '''
import jax
import jax.numpy as jnp

def column(x):
    def level(carry, xk):
        carry = jnp.sin(carry) * xk + jnp.exp(-xk ** 2)
        return carry, jnp.tanh(carry) * xk
    last, out = jax.lax.scan(level, 0.3, x)
    return last + (out ** 2).sum()

@jax.custom_jvp
def own_rule(x):
    return column(x)

@own_rule.defjvp
def _(primals, tangents):
    return jax.jvp(column, primals, tangents)
'''
X = jnp.linspace(-1., 1., 47)


@pytest.fixture(autouse=True)
def _restore_scan():
    yield
    jcm_model.checkpoint_level_loops(False)


def _module(name):
    module = types.ModuleType(name)
    exec(SOURCE, module.__dict__)
    return module


def _checkpoints(fn):
    return str(jax.make_jaxpr(fn)(X)).count('remat')


@pytest.mark.parametrize('name', ['column', 'own_rule'])
def test_same_value_and_gradient(name):
    value, grad = jax.value_and_grad(getattr(_module('jcm.physics.fake'), name))(X)
    jcm_model.checkpoint_level_loops()
    value2, grad2 = jax.value_and_grad(getattr(_module('jcm.physics.fake'), name))(X)
    np.testing.assert_allclose(value2, value, rtol=1e-6)
    np.testing.assert_allclose(grad2, grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('name', ['column', 'own_rule'])
def test_checkpointed_when_differentiated_later(name):
    # like jcm's convection, own_rule is traced again when it is differentiated,
    # which can be long after the function itself was traced
    fn = getattr(_module('jcm.physics.fake'), name)
    assert _checkpoints(lambda x: jax.jvp(fn, (x,), (x,))) == 0
    jcm_model.checkpoint_level_loops()
    fn = getattr(_module('jcm.physics.fake'), name)
    assert _checkpoints(lambda x: jax.jvp(fn, (x,), (x,))) > 0


def test_only_jcm_physics():
    jcm_model.checkpoint_level_loops()
    assert _checkpoints(_module('dinosaur.fake').column) == 0
    assert _checkpoints(_module('jcm.physics.fake').column) > 0


def test_off_and_repeated_calls():
    scan = jax.lax.scan
    jcm_model.checkpoint_level_loops()
    jcm_model.checkpoint_level_loops()
    assert _checkpoints(_module('jcm.physics.fake').column) == 1   # not wrapped twice
    jcm_model.checkpoint_level_loops(False)
    assert jax.lax.scan is scan
