import json, os, sys, collections, datetime, statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
from utils.verifier import PantographVerifier

# Rescore rule lives in the verifier so there is exactly one definition of
# "does this file actually declare a theorem" shared by the live pipeline and
# this offline reprocessing of already-cached traces.
_has_decl = PantographVerifier._has_declaration

REPO = Path(__file__).resolve().parents[2]
SRC = os.environ.get("MIZAR_SOURCE_DIR", str(REPO / "data/locobench/train")) + "/"
IP = os.environ.get("MIZAR_TRACES_DIR", str(REPO / "traces/mizar_dsv4flash")) + "/"
OUT = os.environ.get("MIZAR_OUT_DIR", str(REPO / "data/distilled/mizar_dsv4flash")) + "/"
os.makedirs(OUT, exist_ok=True)

FILES={
 'train_algebraic_structures':['train_algebraic_structures_unlabelled_part1.jsonl','train_algebraic_structures_unlabelled_part2.jsonl'],
 'train_foundations_logic':['train_foundations_logic_unlabelled.jsonl'],
 'train_number_theory':['train_number_theory_unlabelled.jsonl'],
}
u2d={}; src_tot=collections.Counter()
for dom,fs in FILES.items():
    for f in fs:
        for line in open(SRC+f):
            line=line.strip()
            if not line: continue
            u=json.loads(line).get('uuid')
            if u: u2d[u]=dom; src_tot[dom]+=1

RUNS=[('deepseek_v4_flash_full', IP+'deepseek_v4_flash_full/filtered/teacher_traces_all.jsonl'),
      ('deepseek_v4_flash_logic_numtheory', IP+'deepseek_v4_flash_logic_numtheory/filtered_logic_numtheory/teacher_traces_all.jsonl')]

DOMS=list(FILES)
fh_all={d: open(OUT+d+'_all.jsonl','w') for d in DOMS}
fh_hq ={d: open(OUT+d+'.jsonl','w')     for d in DOMS}
S={d: {'n':0,'valid':0,'hq':0,'cot':0,'valid_no_cot':0,'rescored_no_theorem':0,
       'pass1':0,'rep_att':0,'rep_ok':0,'err':collections.Counter(),
       'ctok':0,'ptok':0,'cost':0.0,'gen':0.0,'ver':0.0,'tot':0.0,'runs':collections.Counter()} for d in DOMS}

for run,path in RUNS:
    for line in open(path):
        line=line.strip()
        if not line: continue
        d=json.loads(line)
        dom=u2d.get(d.get('uuid'))
        if dom is None: continue
        s=S[dom]; s['n']+=1; s['runs'][run]+=1
        tc=d.get('teacher_typecheck') or {}
        to=d.get('teacher_output') or {}

        # Rescore: a file that compiles but declares no theorem proves nothing.
        if tc.get('valid') and not _has_decl(to.get('formal_proof') or ''):
            tc['pass1']=False; tc['valid']=False; tc['lean_error_type']='no_theorem'
            tc['rescored']='reclassified: compiled clean but declares no theorem'
            d['teacher_typecheck']=tc
            s['rescored_no_theorem']+=1

        cot=bool((to.get('chain_of_thought') or '').strip())
        valid=bool(tc.get('valid'))
        is_hq=valid and cot                      # require_cot was True for these runs
        d['cot_present']=cot
        d['is_high_quality']=is_hq
        d['require_cot']=True
        d['repair_success']=bool(d.get('repair_success')) and is_hq

        out=json.dumps(d)
        fh_all[dom].write(out+'\n')
        if is_hq: fh_hq[dom].write(out+'\n')
        s['valid']+=valid
        s['hq']+=is_hq
        s['cot']+=cot
        if valid and not cot: s['valid_no_cot']+=1
        if not valid: s['err'][tc.get('lean_error_type') or 'unknown']+=1
        s['pass1']+=bool(tc.get('pass1'))
        s['rep_att']+=bool(d.get('repair_attempted'))
        s['rep_ok'] +=bool(d.get('repair_success'))
        u=d.get('openrouter_usage') or {}
        s['ctok']+=u.get('completion_tokens') or 0
        s['ptok']+=u.get('prompt_tokens') or 0
        s['cost']+=u.get('cost') or 0.0
        for k,f in (('gen','gen_time'),('ver','verify_time'),('tot','total_time')):
            v=d.get(f)
            if isinstance(v,(int,float)): s[k]+=v
for f in list(fh_all.values())+list(fh_hq.values()): f.close()

# infra failures (rows the teacher never produced): derived, see notes
FILTERED_INPUT={'train_algebraic_structures':17987,'train_foundations_logic':7628,'train_number_theory':13508}
NOW=datetime.datetime.now(datetime.timezone.utc).isoformat()

for dom in DOMS:
    s=S[dom]; n=s['n']; fi=FILTERED_INPUT[dom]; tot=src_tot[dom]
    failed=fi-n
    r=lambda x,k=4: round(x,k)
    merge={
      "timestamp_utc":NOW,
      "cache_files":len(s['runs']),
      "source_runs":dict(s['runs']),
      "unique_cached_entries":n,
      "all_entries_file":OUT+dom+'_all.jsonl',
      "high_quality_entries":s['hq'],
      "high_quality_rate":r(s['hq']/n if n else 0,6),
    }
    json.dump(merge, open(OUT+dom+'_merge_metrics.json','w'), indent=2)

    summary={
      "dataset": f"Mizar/{dom}" + ("" if failed==0 and fi==tot else f" (PARTIAL: {100*n/tot:.1f}% of dataset yielded a record)"),
      "teacher": "vllm_endpoint deepseek-ai/DeepSeek-V4-Flash",
      "effort": None,
      "fewshot_in_system": False,
      "few_shot_enabled": True,
      "repair": True,
      "dataset_total_rows": tot,
      "filtered_input_rows": fi,
      "attempted": fi,
      "records_produced": n,
      "teacher_infra_failures": failed,
      "coverage_of_dataset": r(n/tot,4),
      "coverage_of_filtered_input": r(n/fi,4),
      "compiles_pass1": s['valid'],
      "compile_rate_of_records": r(s['valid']/n if n else 0,4),
      "compile_rate_of_attempted": r(s['valid']/fi if fi else 0,4),
      "repair_attempted_count": s['rep_att'],
      "repair_success_count": s['rep_ok'],
      "repair_success_rate": r(s['rep_ok']/s['rep_att'] if s['rep_att'] else 0,4),
      "lean_error_types": dict(s['err'].most_common()),
      "beq_scored_subset": None,
      "beq_note": "BEq+/BEqL not computed: Mizar rows carry no gold_standard_formal_theorem, so there is no reference side for symbolic bidirectional equivalence.",
      "cost_usd_total": r(s['cost'],2),
      "cost_usd_per_example": r(s['cost']/n if n else 0,4),
      "completion_tokens_total": s['ctok'],
      "completion_tokens_mean": int(s['ctok']/n) if n else 0,
      "prompt_tokens_total": s['ptok'],
      "avg_gen_seconds": r(s['gen']/n if n else 0,3),
      "avg_verify_seconds": r(s['ver']/n if n else 0,3),
      "avg_total_seconds": r(s['tot']/n if n else 0,3),
      "generated_utc": NOW,
      "notes": "",
    }
    json.dump(summary, open(OUT+dom+'_results_summary.json','w'), indent=2)
    print(f"{dom}: records={n} compiles={s['valid']} hq={s['hq']} "
          f"(rescored_no_theorem={s['rescored_no_theorem']}, compiles_no_cot={s['valid_no_cot']}) "
          f"infra_fail={failed}")
