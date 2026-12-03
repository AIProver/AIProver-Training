#!/usr/bin/env python3
"""Regenerate Mizar per-domain results summaries.

Scope: every rate is over records the teacher actually returned. The vLLM
connection failures produced no cache row at all, so they are excluded by
construction rather than by filtering.

Quality ladder (each level is a subset of the one above):
  records_scored -> compiles -> high_quality (compiles AND has chain-of-thought)
"compiles" is post-rescore: a file that compiles clean but declares no
theorem/lemma/example is counted as `no_theorem`, not as a passing proof.
"""
import json, collections, datetime, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.dataset_layout import dataset_root, out_path, resolve  # noqa: E402

import os
OUT = os.environ.get("MIZAR_OUT_DIR",
                     str(Path(__file__).resolve().parents[2] / "data/distilled/mizar_dsv4flash")) + "/"
TOKEN_CAP=4096
SRC_ROWS={'train_algebraic_structures':18081,'train_foundations_logic':7628,'train_number_theory':13676}
FILTERED={'train_algebraic_structures':17987,'train_foundations_logic':7628,'train_number_theory':13508}
RUN={'train_algebraic_structures':'deepseek_v4_flash_full (endpoint :8894)',
     'train_foundations_logic':'deepseek_v4_flash_logic_numtheory (endpoint :8893)',
     'train_number_theory':'deepseek_v4_flash_logic_numtheory (endpoint :8893)'}
NOW=datetime.datetime.now(datetime.timezone.utc).isoformat()
r=lambda x,k=4: round(x,k)
# `*_all.jsonl` may sit flat or under all_attempts/; ask the layout for both.
ROOT=dataset_root(Path(OUT))

BEQ=("BEq+/BEqL not computed: Mizar rows carry no gold_standard_formal_theorem, "
     "so there is no reference side for symbolic bidirectional equivalence. "
     "Semantic quality on this split is assessed by the calibrated LLM judge "
     "(scripts/judge_formalrx.py), which needs no reference statement.")



agg=collections.Counter()
for dom in SRC_ROWS:
    n=comp=hq=first=via=rep_att=rep_ok=no_thm=comp_no_cot=0
    ctok=ptok=0; gen=ver=tot=0.0
    err=collections.Counter()
    buck={'complete':[0,0,0],'truncated_at_token_cap':[0,0,0]}
    src=resolve(ROOT, dom+'_all.jsonl') or ROOT/(dom+'_all.jsonl')
    for line in open(src):
        d=json.loads(line); n+=1
        tc=d.get('teacher_typecheck') or {}
        v=bool(tc.get('valid')); h=bool(d.get('is_high_quality'))
        cot=bool(d.get('cot_present'))
        comp+=v; hq+=h
        if tc.get('rescored'): no_thm+=1
        if v and not cot: comp_no_cot+=1
        ra=bool(d.get('repair_attempted')); rs=bool(d.get('repair_success'))
        rep_att+=ra; rep_ok+=rs
        if h and not ra: first+=1
        elif h and rs:   via+=1
        if not v: err[tc.get('lean_error_type') or 'unknown']+=1
        u=d.get('openrouter_usage') or {}
        ct=u.get('completion_tokens') or 0
        ctok+=ct; ptok+=u.get('prompt_tokens') or 0
        b='truncated_at_token_cap' if ct>=TOKEN_CAP else 'complete'
        buck[b][0]+=1; buck[b][1]+=v; buck[b][2]+=h
        for f,acc in (('gen_time','g'),('verify_time','v'),('total_time','t')):
            x=d.get(f)
            if isinstance(x,(int,float)):
                if acc=='g': gen+=x
                elif acc=='v': ver+=x
                else: tot+=x

    src=SRC_ROWS[dom]; fi=FILTERED[dom]; lost=fi-n
    for k,x in [('n',n),('comp',comp),('hq',hq),('first',first),('via',via),('no_thm',no_thm),
                ('cn',buck['complete'][0]),('cv',buck['complete'][1]),('ch',buck['complete'][2]),
                ('tn',buck['truncated_at_token_cap'][0]),('tv',buck['truncated_at_token_cap'][1]),
                ('th',buck['truncated_at_token_cap'][2])]:
        agg[k]+=x

    summary={
      "dataset": f"Mizar/{dom}",
      "teacher": "vllm_endpoint deepseek-ai/DeepSeek-V4-Flash",
      "source_run": RUN[dom],
      "repair": True, "require_cot": True, "few_shot_enabled": True,
      "max_new_tokens": TOKEN_CAP,
      "coverage": {
        "dataset_total_rows": src, "filtered_input_rows": fi,
        "records_returned_by_teacher": n, "connection_failures_no_record": lost,
        "coverage_of_dataset": r(n/src), "coverage_of_filtered_input": r(n/fi),
      },
      "model_performance": {
        "_scope": "Rates are over records_scored — generations the teacher actually "
                  "returned. Connection failures produced no record and are excluded "
                  "by construction, not by filtering.",
        "records_scored": n,
        "compiles": comp,
        "compile_rate": r(comp/n) if n else 0,
        "high_quality": hq,
        "high_quality_rate": r(hq/n) if n else 0,
        "_ladder": "records_scored >= compiles >= high_quality (compiles AND chain_of_thought present)",
        "compiles_first_attempt": first,
        "compiles_after_repair": via,
        "repair_attempted": rep_att,
        "repair_success": rep_ok,
        "repair_success_rate": r(rep_ok/rep_att) if rep_att else 0,
        "rescore": {
          "reclassified_no_theorem": no_thm,
          "_why": "Compiled clean but declared no theorem/lemma/example — imports, "
                  "`variable` lines, a bare class/def, or comments only. Scored as "
                  "passing proofs before the verifier gained a declaration guard.",
          "compiles_without_cot_excluded_from_hq": comp_no_cot,
        },
        "by_generation_completeness": {
          k: {"records": v[0], "compiles": v[1], "high_quality": v[2],
              "compile_rate": r(v[1]/v[0]) if v[0] else 0}
          for k,v in buck.items()
        },
        "lean_error_types": dict(err.most_common()),
      },
      "tokens": {
        "completion_tokens_total": ctok,
        "completion_tokens_mean": int(ctok/n) if n else 0,
        "prompt_tokens_total": ptok,
        "records_at_token_cap": buck['truncated_at_token_cap'][0],
        "share_at_token_cap": r(buck['truncated_at_token_cap'][0]/n) if n else 0,
      },
      "timing": {"avg_gen_seconds": r(gen/n,3) if n else 0,
                 "avg_verify_seconds": r(ver/n,3) if n else 0,
                 "avg_total_seconds": r(tot/n,3) if n else 0},
      "cost_usd_total": 0.0,
      "cost_note": "Teacher was self-hosted on vLLM, not billed through OpenRouter.",
      "beq_note": BEQ,
      "generated_utc": NOW,
      "notes": "",
    }
    json.dump(summary, open(out_path(ROOT, dom+'_results_summary.json'),'w'), indent=2)
    print(f"{dom}: scored={n} compiles={comp} ({100*comp/n:.1f}%) hq={hq} ({100*hq/n:.1f}%) "
          f"no_theorem={no_thm}")

a=agg
print(f"\nTOTAL scored={a['n']} compiles={a['comp']} ({100*a['comp']/a['n']:.1f}%) "
      f"hq={a['hq']} ({100*a['hq']/a['n']:.1f}%) reclassified_no_theorem={a['no_thm']}")
print(f"  complete  : n={a['cn']} compiles={a['cv']} ({100*a['cv']/a['cn']:.1f}%) hq={a['ch']}")
print(f"  truncated : n={a['tn']} compiles={a['tv']} ({100*a['tv']/a['tn']:.1f}%) hq={a['th']}")
