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


# ---------------------------------------------------------------------------- additions
def test_external_split_by_category():
    from hoc.validate import split_external
    ext = np.arange(600, dtype=float)[:, None]
    groups = np.repeat([f"c{i}" for i in range(12)], 50)
    a, b = split_external(ext, 0, groups)
    ga, gb = set(groups[a[:, 0].astype(int)]), set(groups[b[:, 0].astype(int)])
    assert ga and gb and not (ga & gb)                 # no category on both sides
    assert len(a) + len(b) == 600 and abs(len(a) - 300) <= 50
    a2, b2 = split_external(ext, 0)                    # no groups: plain halves
    assert len(a2) == 300 and len(b2) == 300


def test_versions_follow_permissions():
    names = lambda **kw: set(make_versions(MethodCfg(), have_text=True, **kw))
    # course ruling: by default nothing that uses the test images exists
    assert not ({"V3_em", "V4_em", "V5"} & names())
    assert {"V3_em", "V4_em"} <= names(allow_test_prior=True) and "V5" not in names(allow_test_prior=True)
    assert "V5" in names(allow_test_discriminator=True)
    from hoc.runner import method_setup
    base, perms = method_setup({"permissions": {"external_training": False}})
    assert base.use_ext_for_far is False
    assert perms["test_prior"] is False and perms["test_discriminator"] is False
    assert method_setup({})[0].use_ext_for_far is True


def test_gate_report_on_held_out_classes(world):
    data, ext, ctx, _ = world
    model = TreeMethod(MethodCfg()).fit(data, ext, ctx)
    model.predict(data.X[:50])
    for k in ("far_auroc_cv", "far_acc_cv", "near_auroc_cv", "near_acc_cv"):
        assert 0.0 <= model.info[k] <= 1.0
    assert model.info["far_auroc_cv"] > 0.6 and model.info["near_auroc_cv"] > 0.6


def test_selection_prefers_super_accuracy():
    import pandas as pd
    from hoc.runner import pick_best
    t = pd.DataFrame({"method": ["R_always_novel", "V2", "V3"], "super_acc": [0.99, 0.70, 0.90],
                      "super_ce": [9.0, 0.6, 0.3], "sub_ce": [5.0, 0.8, 0.9]})
    assert pick_best(t, "super_acc") == ("V3", 0.90)   # reference rows are never selected
    assert pick_best(t, "sub_ce")[0] == "V2"           # cross-entropies are minimised


def test_prepare_data_and_leaderboard_indices(tmp_path):
    import json, subprocess
    import pandas as pd
    root = os.path.join(os.path.dirname(__file__), "..")
    d = tmp_path / "raw"
    (d / "train_images").mkdir(parents=True); (d / "test_images").mkdir()
    pd.DataFrame({"index": [0, 1, 2], "class": ["bird", "dog", "novel"]}).to_csv(d / "superclass_mapping.csv", index=False)
    pd.DataFrame({"index": [0, 1, 2, 3, 4],
                  "class": ["beagle", "robin, American robin", "hen", "toy terrier", "novel"]}).to_csv(
        d / "subclass_mapping.csv", index=False)
    rows = [("0.jpg", 1, 0), ("1.jpg", 0, 1), ("2.jpg", 0, 2), ("10.jpg", 1, 3)]
    pd.DataFrame(rows, columns=["image", "superclass_index", "subclass_index"]).to_csv(d / "train_data.csv", index=False)
    for im, _, _ in rows:
        (d / "train_images" / im).write_bytes(b"x")
    for im in ("0.jpg", "2.jpg", "10.jpg"):
        (d / "test_images" / im).write_bytes(b"x")
    # a stale example file from an older competition must be ignored
    pd.DataFrame({"image": [f"{i}.jpg" for i in range(50)], "superclass_index": 0, "subclass_index": 0}).to_csv(
        d / "example_test_predictions.csv", index=False)
    out = tmp_path / "prep"
    script = os.path.join(root, "scripts", "prepare_data.py")
    r = subprocess.run([sys.executable, script, "--data-dir", str(d), "--out", str(out), "--expected-test-rows", "3"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    tr, te = pd.read_csv(out / "train.csv"), pd.read_csv(out / "test.csv")
    ci = json.load(open(out / "class_index.json"))
    assert list(te["id"]) == ["0.jpg", "2.jpg", "10.jpg"]       # numeric order, only images on disk
    assert set(tr["subclass"]) == {"beagle", "robin", "hen", "toy terrier"}
    assert ci["super"] == {"bird": 0, "dog": 1} and ci["novel_super"] == 2 and ci["novel_sub"] == 4
    assert ci["sub"]["robin"] == 1 and ci["sub"]["toy terrier"] == 3
    assert "expected_test_ids" not in ci
    # a wrong image count stops the script
    r = subprocess.run([sys.executable, script, "--data-dir", str(d), "--out", str(out), "--expected-test-rows", "50"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "expects 50" in (r.stderr + r.stdout)


def test_check_submission_format():
    import pandas as pd
    from hoc.submission import check_submission
    ok = pd.DataFrame({"image": ["0.jpg", "1.jpg", "2.jpg"], "superclass_index": [0, 3, 2], "subclass_index": [5, 87, 87]})
    assert check_submission(ok, 3, 87, expected_rows=3, expected_images=["0.jpg", "1.jpg", "2.jpg"]) == []
    assert any("rows" in p for p in check_submission(ok, 3, 87, expected_rows=11180))
    assert any("no row" in p for p in check_submission(ok, 3, 87, expected_images=["0.jpg", "1.jpg", "9.jpg"]))
    bad_cols = ok.rename(columns={"image": "id"})
    assert "columns" in check_submission(bad_cols, 3, 87)[0]
    out_of_range = ok.assign(subclass_index=[5, 87, 88])
    assert any("outside" in p for p in check_submission(out_of_range, 3, 87))
    inconsistent = ok.assign(superclass_index=[3, 3, 2])        # novel superclass with known subclass 5
    assert any("novel superclass" in p for p in check_submission(inconsistent, 3, 87))
    dup = ok.assign(image=["0.jpg", "0.jpg", "2.jpg"])
    assert any("duplicated" in p for p in check_submission(dup, 3, 87))


def test_two_encoders_blocks_and_second_distance(tmp_path):
    """Two encoders: concatenated for the heads, separate distance scores, text scores from the
    encoder that has a text tower."""
    from hoc.runner import load_world
    out = str(tmp_path / "syn2")
    cfg = make_synthetic(out, n_train_img=40, n_test=600)
    d = cfg["data"]
    src = emb_dir(d)
    dst = os.path.join(d["cache_dir"], "second")
    os.makedirs(dst)
    rng = np.random.default_rng(0)
    R = np.linalg.qr(rng.normal(size=(64, 64)))[0][:, :48]           # a different 48-d view of the images
    for split in ("train", "test", "external"):
        X = np.load(os.path.join(src, f"{split}.npy"))
        np.save(os.path.join(dst, f"{split}.npy"), (X @ R + 0.05 * rng.normal(size=(len(X), 48))).astype(np.float32))
    d2 = {**d, "encoders": ["synthetic", "second"]}
    d2.pop("encoder")
    data, ext, text, groups, ext_val = load_world(d2, verbose=False)
    assert [b[0] for b in data.blocks] == ["synthetic", "second"] and data.X.shape[1] == 64 + 48
    assert np.allclose(np.linalg.norm(data.X, axis=1), 1.0, atol=1e-4)
    assert text is not None and text.block == (0, 64) and ext.shape[1] == 112 and ext_val is None
    ctx = Context(text, groups)
    v = make_versions(MethodCfg(class_balanced=True), have_text=True, n_blocks=2)
    assert v["V4"].cfg.evidence == ("conf", "dist", "dist2", "text")
    model = v["V4"].fit(data, ext, ctx)
    f = model.bb.far_feats(data.X[:20])
    assert {"knn", "maha", "knn2", "maha2"} <= set(f)
    m, _ = summarize(outer_validation(v["V4"], data, ext, ctx, 3, 0, verbose=False))
    assert m["super_acc"] > 0.6 and m["sub_acc"] > 0.6
    # a separate far-novel validation set: the method then trains on ALL of `ext`
    m2, _ = summarize(outer_validation(v["V3"], data, ext, Context(text, groups, ext_val=ext[:300]), 3, 0, verbose=False))
    assert 0.0 <= m2["super_acc_unseen"] <= 1.0


def test_gate_evidence_from_config():
    """v3: the config names the gate evidence; V3 is the same set without text."""
    from hoc.runner import method_setup
    base, _ = method_setup({"method": {"gate_evidence": ["conf", "knn", "text"], "n_inner": 10}})
    v = make_versions(base, have_text=True, n_blocks=2)
    assert v["V4"].cfg.evidence == ("conf", "knn", "text") and v["V3"].cfg.evidence == ("conf", "knn")
    assert v["V4"].cfg.n_inner == 10
    assert make_versions(MethodCfg(), have_text=True)["V4"].cfg.evidence == ("conf", "dist", "text")


def test_far_gate_evidence_separate(world):
    """v4: the novel-subclass gates and the novel-superclass gate can use different evidence."""
    from hoc.runner import method_setup
    base, _ = method_setup({"method": {"gate_evidence": ["conf", "knn", "text"],
                                       "far_gate_evidence": ["conf", "dist", "text"]}})
    v = make_versions(base, have_text=True)
    assert v["V4"].cfg.evidence == ("conf", "knn", "text")
    assert v["V4"].cfg.far_evidence == ("conf", "dist", "text")
    assert v["V3"].cfg.far_evidence == ("conf", "dist")
    data, ext, ctx, _ = world
    m = v["V4"].fit(data, ext, ctx)
    assert m.far_gate.evidence == ("conf", "dist", "text")
    assert all(g.evidence == ("conf", "knn", "text") for g in m.near_gates.values())
    # without far_gate_evidence both kinds of gate share the evidence, as before
    m3 = make_versions(MethodCfg(gate_evidence=("conf", "knn", "text")), have_text=True)["V4"].fit(data, ext, ctx)
    assert m3.far_gate.evidence == ("conf", "knn", "text")


def test_class_balanced_weights():
    from hoc.heads import class_weights
    y = np.array([0, 0, 0, 1])
    w = class_weights(y, True)
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum()) and class_weights(y, False) is None
