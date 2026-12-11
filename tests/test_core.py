import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoc.config import MethodCfg
from hoc.data import emb_dir, load_external, load_train
from hoc.methods import Context, TreeMethod, make_versions
from hoc.priors import derive_priors, em_prior
from hoc.synthetic import make_synthetic
from hoc.text import TextBank
from hoc.tree import compose_concat, compose_tree, mix_uniform
from hoc.utils import sigmoid
from hoc.validate import outer_validation, sim_counts, summarize


def _random_tree(n=500, S=3, k=4, seed=0):
    rng = np.random.default_rng(seed)
    parent = np.repeat(np.arange(S), k)
    p = rng.dirichlet(np.ones(S) * 0.5, n)
    pi0 = rng.beta(0.5, 0.5, n)
    nu = rng.beta(0.5, 0.5, (n, S))
    q = np.zeros((n, S * k))
    for s in range(S):
        q[:, parent == s] = rng.dirichlet(np.ones(k), n)
    return p, pi0, nu, q, parent


@pytest.mark.parametrize("routing", ["soft", "hard"])
def test_tree_sums_to_one_and_is_consistent(routing):
    p, pi0, nu, q, parent = _random_tree()
    Ps, Pb = compose_tree(p, pi0, nu, q, parent, routing)
    assert np.allclose(Ps.sum(1), 1) and np.allclose(Pb.sum(1), 1)
    assert (Pb >= -1e-12).all()
    # Proposition 1: novel is the most probable superclass => novel is the most probable subclass
    nov = Ps.argmax(1) == Ps.shape[1] - 1
    assert nov.any()
    assert (Pb.argmax(1)[nov] == Pb.shape[1] - 1).all()
    if routing == "soft":   # novel superclass hands ALL its mass to the novel subclass
        assert (Pb[:, -1] >= pi0 - 1e-12).all()
    else:                   # hard: routed through the argmax branch; novel branch => novel with prob 1
        assert np.allclose(Pb[nov, -1], 1.0)


def test_concat_sums_to_one():
    p, pi0, nu, q, parent = _random_tree()
    Ps, Pb = compose_concat(p, pi0, nu, q / 3.0)
    assert np.allclose(Ps.sum(1), 1) and np.allclose(Pb.sum(1), 1) and (Pb >= 0).all()


def test_mix_uniform_only_valid_outputs():
    P = np.array([[0.5, 0.5, 0.0, 0.0]])
    out = mix_uniform(P, np.array([True, True, False, True]), 0.1)
    assert np.isclose(out.sum(), 1) and out[0, 2] == pytest.approx(0.0 * 0.9) and out[0, 3] > 0


def test_priors_from_handout_numbers():
    d = derive_priors(.8042, .9914, .3291, .1310, .6075, .0024)
    f_seen, f_near, f_far = d["shares"]
    assert f_seen == pytest.approx(0.2125, abs=2e-3)
    assert f_near == pytest.approx(0.505, abs=3e-3)
    assert f_far == pytest.approx(0.283, abs=2e-3)
    assert d["near_prior"] == pytest.approx(0.704, abs=3e-3)


def test_em_recovers_prior():
    rng = np.random.default_rng(0)
    pi_tr, pi_te, n = 0.5, 0.2, 20000
    y = rng.random(n) < pi_te
    x = rng.normal(y * 2.0, 1.0)                       # class-conditional N(2,1) vs N(0,1)
    logit_tr = 2.0 * x - 2.0                           # exact log-odds at prior 0.5
    assert abs(em_prior(logit_tr, pi_tr, 0.5) - pi_te) < 0.02


def test_sim_counts_match_mixture():
    a, b, c = sim_counts(1000, 5000, 3000)
    assert a / (a + b + c) == pytest.approx(0.2125, abs=0.01) and c / (a + b + c) == pytest.approx(0.2826, abs=0.01)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("syn"))
    cfg = make_synthetic(out, n_train_img=60, n_test=1500)
    d = cfg["data"]
    data, ext = load_train(d), load_external(d)
    text = TextBank(os.path.join(emb_dir(d), "text.npz"), d["vocab"], data.sub_names, data.parent, data.super_names)
    return data, ext, Context(text), text


def test_text_blocking(world):
    data, _, _, text = world
    kept = data.kept.copy()
    full = text._allowed_sib(0, text._kept_names(kept))
    kept[0] = False  # forget one known class -> its raw sibling entry is no longer blocked
    fewer = text._allowed_sib(0, text._kept_names(kept))
    assert len(fewer) == len(full) + 1


def test_pipeline_pattern(world):
    data, ext, ctx, _ = world
    v = make_versions(MethodCfg(), have_text=True)
    out = {}
    for name in ("R_always_novel", "V0", "V2", "V3", "V4"):
        res = outer_validation(v[name], data, ext, ctx, 3, 0, verbose=False)
        out[name], _ = summarize(res)
    # the plan's predicted reference pattern
    assert out["R_always_novel"]["sub_acc"] == pytest.approx(0.788, abs=0.02)
    assert out["V0"]["sub_acc_unseen"] == 0.0
    assert out["V2"]["sub_acc_seen"] == 0.0 and out["V2"]["sub_acc_unseen"] == 1.0
    assert out["V2"]["sub_ce"] < out["V0"]["sub_ce"]
    # trained gates must beat constant gates
    assert out["V3"]["sub_ce"] < out["V2"]["sub_ce"] and out["V3"]["super_acc"] > out["V2"]["super_acc"]


def test_hard_routing_keeps_consistency_end_to_end(world):
    data, ext, ctx, _ = world
    model = TreeMethod(MethodCfg(routing="hard")).fit(data, ext, ctx)
    Ps, Pb = model.predict(data.X[:300])
    nov = Ps.argmax(1) == data.S
    assert (Pb.argmax(1)[nov] == data.K).all()
