"""src/obs_radiance_operator.py, the two-head radiance operator, on a
synthetic bundle (radiance_toy.make_bundle): forward against a written-out
reference, input assembly, the q top-level fill, the clw clip, the gradient
against finite differences, the adjoint dot-product test, and bundle-version
checks.

The operator file is a byte-identical copy of radianced's
`radianced/operator.py` (NOAA-PSL/radianced, release
decoders-lw4dvar-2026-12): test_operator_is_the_released_copy pins its hash,
so a change here has to come from radianced, in the same release as the
decoders it reads.
"""

import hashlib
import os

import pytest
import torch

from obs_radiance_operator import RadianceOperator
from radiance_toy import make_bundle, operator_inputs, reference

SRC = os.path.join(os.path.dirname(__file__), '..', '..', 'src')
# sha256 of radianced/operator.py and radianced/scene_bc.py at the commit
# tagged decoders-lw4dvar-2026-12 (8c4a606)
RELEASED = {
    'obs_radiance_operator.py': '023e7037035af40fb4a6b94ab368ba4db40064be364f5553e54ad451f4617808',
    'scene_bc.py': '95640f101b21fa2188594dd3d8390d561c240b1c243f72d381da4576672bc2c0',
}
NCH, K = 5, 2


@pytest.fixture()
def op(tmp_path):
    path = tmp_path / "bundle.pt"
    torch.save(make_bundle(), path)
    return RadianceOperator.load(str(path)).double()


@pytest.mark.parametrize('name', sorted(RELEASED))
def test_operator_is_the_released_copy(name):
    with open(os.path.join(SRC, name), 'rb') as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == RELEASED[name], (
            f"src/{name} differs from radianced's released copy: change it in radianced and copy it here")


def test_forward_matches_reference(op):
    b = make_bundle()
    fields, obs = operator_inputs()
    x = op.assemble(fields, obs)
    z = torch.randn(x.shape[0], K, dtype=torch.float64)
    for zz in (None, z):
        tb, _, log_sig = op(x, zz)
        tb_ref, ls_ref = reference(b, x, zz)
        assert torch.allclose(tb, tb_ref, atol=1e-9)
        assert torch.allclose(log_sig, ls_ref, atol=1e-9)


def test_assemble_columns(op):
    fields, obs = operator_inputs()
    x = op.assemble(fields, obs)
    f = op.input_features
    assert x.shape == (6, len(f))
    assert torch.equal(x[:, f.index("tmp-1")], fields["t"][1])
    assert torch.equal(x[:, f.index("above-0")], torch.ones(6, dtype=torch.float64))  # 100 hPa < sp
    assert torch.equal(x[:, f.index("sat-1")], (obs["sat_id"] == 1).double())
    assert torch.equal(x[:, f.index("Obs_Time")], torch.zeros(6, dtype=torch.float64))  # default


def test_missing_top_q_level_filled_with_training_mean(op):
    fields, obs = operator_inputs()
    full = op.assemble(fields, obs)
    fields["q"] = fields["q"][1:]
    x = op.assemble(fields, obs)
    i = op.input_features.index("spfh-0")
    assert torch.allclose(x[:, i], op.x_mean[i].double().expand(6))
    assert torch.equal(x[:, i + 1:], full[:, i + 1:])


def test_clw_obs_clipped(op):
    fields, obs = operator_inputs()
    obs["clw_obs"] = torch.full((6,), 1000.0)   # the obs files' missing flag
    a = op(op.assemble(fields, obs))[0]
    obs["clw_obs"] = torch.full((6,), 3.0)
    assert torch.allclose(a, op(op.assemble(fields, obs))[0])


def test_gradient_matches_finite_difference(op):
    """The autograd gradient of w . Tb, w.r.t. the inputs and the emissivity
    control z, against a central difference along a random direction."""
    fields, obs = operator_inputs()
    x = op.assemble(fields, obs).requires_grad_(True)
    g_ = torch.Generator().manual_seed(2)
    z = torch.randn(6, K, generator=g_, dtype=torch.float64).requires_grad_(True)
    w = torch.randn(6, NCH, generator=g_, dtype=torch.float64)
    # a step of the same size for every input in the decoder's normalized units
    dx = torch.randn(x.shape, generator=g_, dtype=torch.float64) * op.x_std
    dz = torch.randn(z.shape, generator=g_, dtype=torch.float64)
    gx, gz = torch.autograd.grad((op(x, z)[0] * w).sum(), (x, z))
    h = 1e-5
    with torch.no_grad():
        fd = ((op(x + h * dx, z + h * dz)[0] * w).sum() - (op(x - h * dx, z - h * dz)[0] * w).sum()) / (2 * h)
    ad = (gx * dx).sum() + (gz * dz).sum()
    assert abs(float(fd - ad)) <= 1e-6 * abs(float(fd))


def test_adjoint_dot_product(op):
    """<J v, w> = <v, J^T w> for the operator's Jacobian J = dTb/dx, the
    tangent linear from forward-mode autodiff, the adjoint from reverse."""
    fields, obs = operator_inputs()
    x = op.assemble(fields, obs)
    g_ = torch.Generator().manual_seed(3)
    v = torch.randn(x.shape, generator=g_, dtype=torch.float64)
    w = torch.randn(6, NCH, generator=g_, dtype=torch.float64)
    _, jv = torch.func.jvp(lambda xx: op(xx)[0], (x,), (v,))
    _, vjp = torch.func.vjp(lambda xx: op(xx)[0], x)
    (jtw,) = vjp(w)
    lhs, rhs = float((jv * w).sum()), float((v * jtw).sum())
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), 1.0)


def test_bundle_versions(tmp_path):
    torch.save(make_bundle(version="atms_twohead/1"), tmp_path / "old.pt")
    RadianceOperator.load(str(tmp_path / "old.pt"))
    torch.save(make_bundle(version="twohead/99"), tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="bundle version"):
        RadianceOperator.load(str(tmp_path / "bad.pt"))
