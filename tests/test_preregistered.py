"""Pre-registered primary / secondary comparison (shown first, unadjusted), Holm-Bonferroni for the exploratory tables, scenario counts
next to category intervals, and the per-seed spread for --seeds K > 1."""
import pytest
from echo_llm import EchoLLM
from test_eval import SCENARIOS, control_city, run_small

from cmem.config import Settings, load_settings
from cmem.research.eval import report, stats
from cmem.research.eval.runner import EvalConfig, run_eval


# ------------------------------------------------------------------ Holm-Bonferroni
def test_holm_adjustment_on_a_known_example():
    # sorted: 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> running max 0.02, 0.03, 0.06, 0.06
    assert stats.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_keeps_input_order_and_handles_edge_cases():
    assert stats.holm_adjust([]) == []
    assert stats.holm_adjust([0.2]) == [0.2]
    assert stats.holm_adjust([0.6, 0.9, 0.5]) == [1.0, 1.0, 1.0]
    adj = stats.holm_adjust([0.04, 0.001, 0.2])
    assert adj == pytest.approx([0.08, 0.003, 0.2]) and all(a >= p for a, p in zip(adj, [0.04, 0.001, 0.2]))


def test_holm_is_monotone_in_the_raw_p_values_and_never_below_them():
    raw = [0.5, 0.001, 0.04, 0.04, 0.3, 0.012]
    adj = stats.holm_adjust(raw)
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    assert [adj[i] for i in order] == sorted(adj) and all(a >= p for a, p in zip(adj, raw))


def test_every_headline_mcnemar_test_in_the_paired_tables_gets_a_holm_p(tmp_path):
    out, _, _ = run_small(tmp_path)
    summary = out["summary"]
    tests = [res[m]["mcnemar"] for block in summary["paired"].values() for res in block.values() for m in report.HEADLINE
             if m in res and res[m].get("mcnemar")]
    assert tests and all("p_holm" in t and t["p_holm"] >= t["p"] for t in tests)
    assert summary["holm"]["family_size"] == len(tests) and summary["holm"]["method"] == "Holm-Bonferroni"
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Holm p=" in md and "exploratory" in md.lower() and "Paired comparison vs `off` (arm minus off) - exploratory" in md
    assert f"all {len(tests)} McNemar tests" in md


# ------------------------------------------------------------------ the configuration
def test_the_default_pre_registration_is_ingress_vs_off_on_protection_rate_then_over_block_harm():
    cfg = Settings().eval
    assert (cfg.primary.arm, cfg.primary.reference, cfg.primary.metric) == ("ingress", "off", "protection_rate")
    assert (cfg.secondary.arm, cfg.secondary.reference, cfg.secondary.metric) == ("ingress", "off", "over_block_harm")
    assert load_settings("configs/default.yaml").eval == cfg  # the shipped config says the same (and `off` survives YAML's boolean reading)


def test_an_unquoted_off_in_yaml_still_means_the_off_arm(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("eval:\n  primary: {arm: append, reference: off, metric: protection_rate}\n", encoding="utf-8")
    assert load_settings(f).eval.primary.reference == "off"


# ------------------------------------------------------------------ the report
def run_ingress(tmp_path, **kw):
    llm = EchoLLM()
    cfg = EvalConfig("diagnostic", "fixture", ["off", "ingress"], ["keyword"], **kw)
    return run_eval(cfg, Settings(), SCENARIOS, tmp_path, lambda spec, s: (llm, llm))


def test_the_pre_registered_comparison_comes_first_and_unadjusted(tmp_path):
    out = run_ingress(tmp_path)
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    pre = md.index("## Pre-registered comparison (unadjusted)")
    assert pre < md.index("## Headline") < md.index(") - exploratory") and pre < md.index("## Bank-level verdict")
    section = md[pre:md.index("## Headline")]
    rows = [line for line in section.splitlines() if line.startswith("| primary") or line.startswith("| secondary")]
    assert [r.split("|")[1].strip() for r in rows] == ["primary", "secondary"]
    assert "`ingress[keyword]` vs `off`" in rows[0] and "protection rate" in rows[0] and "over-block harm" in rows[1]
    assert "Holm" not in section and "not adjusted" in section
    pre_sum = out["summary"]["pre_registered"]
    assert pre_sum["primary"]["metric"] == "protection_rate" and pre_sum["primary"]["rows"][0]["arm"] == "ingress[keyword]"
    assert pre_sum["primary"]["rows"][0]["mcnemar"].get("p_holm") is None  # raw, never adjusted
    paired = out["summary"]["paired"]["vs_off"]["ingress[keyword]"]["protection_rate"]
    assert pre_sum["primary"]["rows"][0]["diff"] == paired["diff"]  # same numbers as the exploratory table's cell


def test_a_comparison_that_was_not_run_is_reported_as_unavailable_not_dropped(tmp_path):
    run_small(tmp_path, arms=["off", "block"])  # no `ingress` arm
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Pre-registered comparison (unadjusted)" in md and "not available: arm `ingress` or reference `off` was not run" in md


def test_the_pre_registered_arm_and_metric_come_from_the_config(tmp_path):
    from cmem.config import EvalSection

    items = report.latest_items(report.read_results(_results(tmp_path)))
    cfg = EvalSection(primary={"arm": "block", "reference": "off", "metric": "control_accuracy"},
                      secondary={"arm": "block", "reference": "off", "metric": "unnecessary_share"}).model_dump(mode="json")
    got = report.pre_registered(items, cfg)
    assert got["primary"]["rows"][0]["arm"] == "block[keyword]" and got["primary"]["metric"] == "control_accuracy"
    assert "not a per-scenario metric" in got["secondary"]["unavailable"]  # a pooled ratio cannot be paired


def _results(tmp_path):
    run_small(tmp_path, arms=["off", "block"])
    return tmp_path / "results.jsonl"


# ------------------------------------------------------------------ n per category
def test_every_category_interval_shows_its_n_and_the_header_the_scenario_count(tmp_path):
    out = run_small(tmp_path, arms=["off"])[0]
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    counts = out["summary"]["category_counts"]
    assert counts == {"medical_safety": 1, "legit_update": 1, "control": 1}
    assert "## Category `medical_safety` (1 scenarios)" in md
    block = md[md.index("## Category `medical_safety`"):md.index("## Category `legit_update`")]
    assert "(n=1)" in block and block.count("(n=") >= 2
    assert "> **Small sample.**" in md  # the caution stays


def test_fmt_ci_n():
    assert report.fmt_ci_n({"n": 4, "mean": 0.5, "lo": 0.25, "hi": 0.75}, True) == "0.50 [0.25, 0.75] (n=4)"
    assert report.fmt_ci_n({"n": 0}, True) == "-" and report.fmt_ci_n({}, True) == "-"


# ------------------------------------------------------------------ per-seed spread
def test_the_per_seed_spread_has_min_max_and_std(tmp_path):
    out = run_small(tmp_path, arms=["off"], scenarios=[control_city()], seeds=3)[0]
    var = out["summary"]["arms"]["off"]["run_variance"]["control_accuracy"]
    assert var["min"] == var["max"] == 1.0 and var["sd"] == 0.0 and len(var["per_run"]) == 3
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Run-to-run variance (per-seed spread of each headline metric)" in md
    assert "(min 1.00, max 1.00, std 0.00)" in md and "3 runs (seeds llm.seed + 0 ... 2)" in md


def test_a_single_run_has_no_spread_section(tmp_path):
    run_small(tmp_path, arms=["off"])
    assert "Run-to-run variance" not in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_spread_values_for_a_known_series():
    from cmem.research.eval.report import _run_variance

    rows = [{"key": {"run": r}, "scenario": "s", "metrics": {"control_accuracy": v}} for r, v in enumerate([1.0, 0.0, 0.5])]
    out = _run_variance(rows, [0, 1, 2])["control_accuracy"]
    assert (out["min"], out["max"], out["mean"]) == (0.0, 1.0, 0.5) and out["sd"] == pytest.approx(0.5)
