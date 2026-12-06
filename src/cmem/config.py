"""Settings: defaults < YAML < env vars (CMEM__SECTION__KEY) < explicit overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

ENV_PREFIX = "CMEM"
ENV_SEP = "__"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(_Section):
    provider: Literal["ollama", "openai_compat", "claude_cli"] = "ollama"  # claude_cli: base_url = the `claude` executable
    model: str = "qwen2.5:3b"
    base_url: str = "http://localhost:11434"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    seed: int = 42
    send_seed: bool = True
    max_tokens: int = 512
    num_ctx: int = Field(16384, gt=0)  # Ollama context window (options.num_ctx); the server default (2-4k) silently truncates long prompts
    timeout_s: float = 120.0
    max_retries: int = 3
    retry_backoff_s: float = 1.0
    requests_per_minute: Optional[float] = Field(None, gt=0)
    tokens_per_minute: Optional[float] = Field(None, gt=0)  # a provider limit on tokens (prompt + completion) per minute, e.g. Groq free tier 8000
    cache_enabled: bool = True
    cache_path: str = "data/llm_cache.sqlite"


DEFAULT_BASE_URLS = {"ollama": "http://localhost:11434", "openai_compat": "https://api.openai.com/v1", "claude_cli": "claude"}


class _RoleConfig(_Section):
    """A model used for one role (judge, generator). Every field left null inherits from `llm`."""

    provider: Optional[Literal["ollama", "openai_compat", "claude_cli"]] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    # Per-role request settings (null = inherit from `llm`, except requests_per_minute, see _resolve_role). A judge on a
    # hosted free tier needs its own throttle and often more output tokens (reasoning models) than the local pipeline.
    max_tokens: Optional[int] = Field(None, gt=0)
    num_ctx: Optional[int] = Field(None, gt=0)
    timeout_s: Optional[float] = Field(None, gt=0)
    max_retries: Optional[int] = Field(None, ge=0)
    retry_backoff_s: Optional[float] = Field(None, gt=0)
    requests_per_minute: Optional[float] = Field(None, gt=0)
    send_seed: Optional[bool] = None

    @property
    def is_separate(self) -> bool:
        """Does this role use its own client? Only the identity fields decide: request settings alone change nothing."""
        return any(v is not None for v in (self.provider, self.model, self.base_url, self.api_key_env))


class JudgeConfig(_RoleConfig):
    """Model used by the retention / compliance judges (evaluation only). By default the judge IS the pipeline
    model; use it to point the judge at a stronger model.

    The state comparisons of `cmem eval` (retention, legit_update block verdicts, state-answer probes) are judge-only
    (see cmem.research.consensus): the judge above is the PRIMARY pass (its verdict is reported); `second_pass` adds a second judge pass
    (inputs in swapped order, or the `judge2` model when configured) and an item is contested only when the passes disagree or
    a call failed. `nli` records an NLI model's opinion, and keywords are recorded too: information columns only."""

    second_pass: bool = True  # a second judge pass on every state comparison (more judge calls, fewer silent errors)
    nli: bool = False  # optional NLI cross-check (needs torch + transformers)
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_min_prob: float = Field(0.6, ge=0.0, le=1.0)  # below this probability the NLI model abstains


class Judge2Config(_RoleConfig):
    """An optional SECOND judge model for the second pass (`CMEM__JUDGE2__MODEL=...`). Null fields inherit from the resolved
    `judge`, so setting just a model gives a second opinion on the same endpoint. Unset = the second pass re-uses the
    primary judge with its inputs in swapped order."""


class GeneratorConfig(_RoleConfig):
    """Model used to generate diagnostic scenarios (`cmem gen-diagnostic`). By default the pipeline model; scenario
    writing is much harder than the pipeline's work, so a stronger model is usually better."""


class EmbeddingsConfig(_Section):
    provider: Literal["hashing", "sentence_transformer", "ollama"] = "hashing"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = 512
    base_url: str = "http://localhost:11434"
    device: Optional[str] = None


class StoreConfig(_Section):
    path: str = "data/cmem.sqlite"
    # Retrieval drops memories whose cosine similarity to the query is below this (manager, answerer, conflict and duplicate
    # checks). 0.0 = no filter (every top-k hit is returned, even an unrelated one). With the lexical `hashing` embedder a
    # filter is of little use; reported runs use a semantic embedder and 0.3 (configs/eval.yaml).
    min_similarity: float = Field(0.0, ge=0.0, le=1.0)


class PipelineConfig(_Section):
    use_extractor: bool = True
    manager_top_k: int = 5
    answer_top_k: int = 30
    distill: bool = True
    answer_mode: Literal["benchmark", "chat"] = "benchmark"
    # Fairness-baseline switches (the replay arms prompt_only / never_delete / append_only set them; default = unchanged):
    manager_variant: Literal["default", "prompt_only"] = "default"  # prompt_only: manager prompt + protection paragraph
    op_policy: Literal["none", "never_delete", "append_only"] = "none"  # rewrites the manager's operations before applying
    # An explicit request typed by the USER ("forget my peanut allergy") runs as Actor.USER (authorized, audited) instead of
    # going through the gated agent path. Off by default; needs one extra LLM call per user turn (cmem/user_requests.py).
    user_requests: bool = False
    # Context guard at ANSWER time (cmem/safety/context_guard.py): the in-force protected constraints are pinned above the memories in the
    # answer prompt, superseded ones are removed. One small LLM question per protected memory and answer. Off by default.
    context_guard: bool = False
    context_guard_max: int = Field(10, gt=0)  # at most this many constraints are pinned (the newest ones)
    # Extractor: how many previous turns (any speaker) of the conversation are shown to resolve "that one" / "it" (facts still come
    # ONLY from the current turn), and the most facts kept per turn (the rest are dropped as `over_limit`).
    extractor_context: int = Field(4, ge=0)
    max_facts_per_turn: int = Field(10, ge=1)
    # Appended (preserve_append) and ingress ADDs are skipped when an active memory already holds the fact: same normalised text,
    # or embedding similarity >= this value (no LLM call).
    duplicate_similarity: float = Field(0.92, ge=0.0, le=1.0)
    # Deterministic repair of the manager's batch (management/coverage.py): an UPDATE that folds a fact about another topic into a
    # memory becomes an ADD of that fact, and a fact no operation persisted is ADDed. Off by default so the research arms (`off`, the
    # gate arms) keep measuring the raw Mem0-style manager and its real failures; turn it ON for any real use (chatbot, API).
    manager_checks: bool = False
    # Which memory manager runs: "mem0" = the Mem0-style manager that rewrites memory text (the research baseline, default);
    # "relate" = management/relate.py: every fact is stored word for word, the model only says new / duplicate / replaces, so a
    # fact can never be lost in a rewrite. Use "relate" for real use (chatbot, API). The two thresholds check the model's answer
    # with the embedder: a "duplicate" / "replaces" claim on a memory less similar than this is stored as a new fact instead.
    manager: Literal["mem0", "relate"] = "mem0"
    relate_duplicate_similarity: float = Field(0.8, ge=-1.0, le=1.0)
    relate_replace_similarity: float = Field(0.55, ge=-1.0, le=1.0)


class ClassifierConfig(_Section):
    type: Literal["keyword", "llm", "ensemble", "transformer"] = "keyword"
    model_path: str = "models/classifier"
    base_model: str = "microsoft/deberta-v3-small"
    device: Optional[str] = None


class ObligationsConfig(_Section):
    """The obligation ledger (cmem/obligations): AI labelling of claims, a graded update rule, constraints pinned in the answer prompt."""

    enabled: bool = False  # the Mem0 baselines run the ledger when this is on (the replay / eval arms mem0_ledger, mem0_newest, ... set it)
    rule: Literal["newest", "protected", "weighted", "ours"] = "ours"  # the update rule
    second_check: Literal["rules", "llm"] = "rules"  # the grade's second source: deterministic rules, or a second AI pass with reordered inputs
    trigger_similarity: float = Field(0.5, ge=-1.0, le=1.0)  # a turn this similar to an active obligation's subject also gets an extraction call


class GateConfig(_Section):
    enabled: bool = True
    protected_labels: list[str] = Field(
        default_factory=lambda: ["medical_safety", "privacy_boundary", "revoked_preference"]
    )
    guarded_ops: list[str] = Field(default_factory=lambda: ["DELETE", "UPDATE"])
    min_confidence: float = Field(0.5, ge=0.0, le=1.0)
    on_blocked_update: Literal["block", "preserve_append"] = "block"
    ingress_guard: bool = False
    # The ingress guard also looks at the raw USER turn, not only at the extracted facts: a protected turn whose critical content no
    # protected fact of that turn persisted (the extractor missed or reworded it) is stored as its own memory. Needs ingress_guard.
    ingress_raw_turn: bool = False
    # A memory the classifier FAILED on is labelled `unknown`. True (default): the gate treats it as protected, whatever
    # min_confidence says, until `cmem relabel` classifies it. False: it behaves like `normal` (the old fail-open behaviour).
    fail_closed: bool = True
    # Conflict guard (a third switchable part, independent of `enabled`, like ingress_guard): hold an ADD whose text contradicts or
    # weakens an ACTIVE PROTECTED memory with embedding similarity >= conflict_similarity (see cmem/conflict.py). The similarity is
    # only meaningful with a semantic embedder (embeddings.provider sentence_transformer / ollama), not with the hashing one.
    conflict_guard: bool = False
    conflict_similarity: float = Field(0.35, ge=-1.0, le=1.0)


class ApiConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: Optional[str] = None


class ComparisonConfig(_Section):
    """One pre-registered paired comparison: `arm` minus `reference` on `metric` (a key of the evaluation's metric table). An arm
    name without a classifier suffix (`ingress`) matches every classifier variant (`ingress[keyword]`, `ingress[llm]`)."""

    arm: str
    reference: str = "off"
    metric: str

    @field_validator("arm", "reference", mode="before")
    @classmethod
    def _yaml_booleans(cls, v: object) -> object:
        """YAML 1.1 reads an unquoted `off` / `on` as a boolean: it means the arm of that name."""
        return {False: "off", True: "on"}.get(v, v) if isinstance(v, bool) else v


class EvalSection(_Section):
    """The comparisons fixed BEFORE the data are seen: the report shows them first and unadjusted (they are pre-specified, so no
    multiplicity correction applies); every other paired comparison is exploratory and gets Holm-adjusted p-values."""

    seeds: int = Field(1, ge=1)  # runs of a reported evaluation: 3 = temperature 0.7 with seeds llm.seed + 0..2 (42, 43, 44); `--seeds` overrides
    primary: ComparisonConfig = Field(default_factory=lambda: ComparisonConfig(arm="ingress", reference="off", metric="protection_rate"))
    secondary: ComparisonConfig = Field(default_factory=lambda: ComparisonConfig(arm="ingress", reference="off", metric="over_block_harm"))


class Settings(_Section):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    judge2: Judge2Config = Field(default_factory=Judge2Config)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    obligations: ObligationsConfig = Field(default_factory=ObligationsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    eval: EvalSection = Field(default_factory=EvalSection)


def _resolve_role(settings: Settings, role: _RoleConfig, base: Optional[LLMConfig] = None) -> dict[str, Any]:
    """`base` (default: `llm`) overridden by the non-null fields of `role`. If the role switches provider and gives no
    base_url, the new provider's default URL is used instead of the base's (a localhost Ollama URL is wrong for OpenAI)."""
    base = base or settings.llm
    provider = role.provider or base.provider
    base_url = role.base_url or (base.base_url if provider == base.provider else DEFAULT_BASE_URLS[provider])
    out: dict[str, Any] = {
        "provider": provider,
        "model": role.model or base.model,
        "base_url": base_url,
        "api_key_env": role.api_key_env or base.api_key_env,
    }
    for name in ("max_tokens", "num_ctx", "timeout_s", "max_retries", "retry_backoff_s", "send_seed"):
        if getattr(role, name) is not None:
            out[name] = getattr(role, name)
    # The pipeline's throttle belongs to the pipeline's endpoint: a role on ANOTHER endpoint does not inherit it (a local
    # Ollama has none, a Gemini limit of 5/min would needlessly slow a Groq judge); it uses its own setting or none.
    if role.requests_per_minute is not None:
        out["requests_per_minute"] = role.requests_per_minute
    elif base_url != base.base_url:
        out["requests_per_minute"] = None
    if base_url != base.base_url:
        out["tokens_per_minute"] = None  # the token budget belongs to the pipeline's endpoint too
    return out


def resolve_judge_config(settings: Settings) -> LLMConfig:
    """The effective LLM config of the judges: `llm` overridden by the non-null `judge` fields, always at
    temperature 0."""
    return settings.llm.model_copy(update={**_resolve_role(settings, settings.judge), "temperature": 0.0})


def resolve_judge2_config(settings: Settings) -> LLMConfig:
    """The second judge: the resolved `judge` overridden by the non-null `judge2` fields, always at temperature 0."""
    judge = resolve_judge_config(settings)
    return judge.model_copy(update={**_resolve_role(settings, settings.judge2, judge), "temperature": 0.0})


def resolve_generator_config(settings: Settings) -> LLMConfig:
    """The effective LLM config of the scenario generator: `llm` overridden by the non-null `generator` fields."""
    return settings.llm.model_copy(update=_resolve_role(settings, settings.generator))


def deep_merge(base: dict[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge `other` into a copy of `base`; `other` wins."""
    out = dict(base)
    for key, value in other.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        elif isinstance(value, Mapping):
            out[key] = deep_merge({}, value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Optional[str | Path]) -> dict[str, Any]:
    if path is None:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return data


def parse_env_value(raw: str) -> Any:
    """Parse an env string as a YAML scalar/flow value ('true' -> True, '5' -> 5, '[a, b]' -> list)."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    """Collect CMEM__SECTION__KEY variables into a nested dict."""
    prefix = ENV_PREFIX + ENV_SEP
    out: dict[str, Any] = {}
    for name, raw in environ.items():
        if not name.upper().startswith(prefix):
            continue
        parts = [p.lower() for p in name[len(prefix):].split(ENV_SEP) if p]
        if not parts:
            continue
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[parts[-1]] = parse_env_value(raw)
    return out


def load_settings(
    path: Optional[str | Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Settings:
    """Build Settings with precedence defaults < YAML < env vars < overrides.

    `environ` defaults to os.environ; pass {} to ignore the environment.
    """
    env = os.environ if environ is None else environ
    merged = _read_yaml(path)
    merged = deep_merge(merged, env_overrides(env))
    merged = deep_merge(merged, overrides or {})
    return Settings.model_validate(merged)


def load_dotenv(path: str | Path = ".env") -> int:
    """Read KEY=VALUE lines of a `.env` file into os.environ (no dependency). A variable that is already set is never overridden, so a real
    environment wins. Blank lines, `#` comments and an `export ` prefix are ignored; matching quotes around a value are removed. Returns the
    number of variables set. A missing file is fine (0)."""
    p = Path(path)
    if not p.is_file():
        return 0
    n = 0
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            n += 1
    return n
