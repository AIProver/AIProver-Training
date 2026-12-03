"""Backward-compatible re-exports. Import directly from the submodules instead."""

from .constants import (  # noqa: F401
    DEFAULT_LOCAL_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_MODEL_PRESETS,
    TEACHER_SYSTEM_PROMPT,
)
from .verifier import PantographVerifier  # noqa: F401
from .cache import (  # noqa: F401
    TraceCache,
    cache_path_for_shard,
    compute_mirror_cache_dir,
    deduplicate_cache_file,
    merge_shards,
    slice_lines_for_shard,
    strip_no_cot_entries,
    write_distill_metrics,
)
from .prompts import (  # noqa: F401
    build_teacher_prompt,
    build_repair_prompt,
    load_few_shot_examples,
    parse_teacher_output,
)
from .generators import (  # noqa: F401
    load_local_teacher,
    sum_usage_dicts,
)
from .config import (  # noqa: F401
    cfg_int,
    load_shell_config,
    resolve_openrouter_api_key,
)
from .pipeline import (  # noqa: F401
    combine_baseline_with_new_traces,
    distill_from_lines,
    filter_failed_from_baseline,
)
