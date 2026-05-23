"""
nli_common.py
=============
Shared library for ELECTRA + RoBERTa NLI debiasing experiments.
"""
from __future__ import annotations
import os, gc, csv, json, math, time, random, re, shutil, logging, warnings
import inspect as _inspect, traceback
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from datasets import (
    load_dataset, Dataset, concatenate_datasets, disable_progress_bar,
    ClassLabel, Value,
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    set_seed,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
logger = logging.getLogger("nli")

# ---------------------------------------------------------------------------
# Cross-version compat shims
# ---------------------------------------------------------------------------
_TRAINER_PARAMS = set(_inspect.signature(Trainer.__init__).parameters.keys())
_TRAINER_HAS_PROCESSING_CLASS = "processing_class" in _TRAINER_PARAMS
_TRAINER_HAS_TOKENIZER        = "tokenizer"         in _TRAINER_PARAMS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SEED  = 42
MAX_LEN       = 128
NUM_LABELS    = 3
LABEL_3WAY    = ["entailment", "neutral", "contradiction"]
DFL_USE_CANONICAL = True
DFL_PAPER_ALPHA   = 0.25


# ===========================================================================
# Reproducibility & logging
# ===========================================================================

def setup_determinism(seed: int = DEFAULT_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark     = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
        try: torch.set_float32_matmul_precision("high")
        except Exception: pass


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
        handlers=[logging.FileHandler(log_path, mode="a"),
                  logging.StreamHandler()], force=True)
    for noisy in ("httpx","httpcore","urllib3","filelock","fsspec",
                  "datasets","datasets.builder","datasets.arrow_dataset",
                  "transformers.tokenization_utils_base",
                  "transformers.configuration_utils",
                  "transformers.modeling_utils","accelerate"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for vn in ("huggingface_hub","huggingface_hub.utils._http",
               "huggingface_hub.file_download","huggingface_hub.repocard"):
        logging.getLogger(vn).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=r".*HF_TOKEN.*")
    warnings.filterwarnings("ignore", message=r".*warmup_ratio.*")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]     = "1"
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"]            = "false"
    try:
        from huggingface_hub.utils import disable_progress_bars as _hf_dpb; _hf_dpb()
    except Exception: pass
    try:
        import transformers as _tf
        _tf.logging.set_verbosity_warning(); _tf.logging.disable_progress_bar()
    except Exception: pass
    disable_progress_bar()


# ===========================================================================
# DDP helpers
# ===========================================================================

def is_main_process() -> bool:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception: pass
    return True

def world_size() -> int:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception: pass
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))

def barrier() -> None:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized(): dist.barrier()
    except Exception: pass


# ===========================================================================
# GPU autodetection
# ===========================================================================

def autodetect_gpu_profile(model_size: Literal["small","base"] = "base") -> Dict[str,Any]:
    if not torch.cuda.is_available():
        return {"bs":8,"bs_dual":4,"bf16":False,"fp16":False,"mem_gb":0.0,"gpu_name":"cpu"}
    props  = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / 1e9
    name   = props.name
    bf16_ok = torch.cuda.is_bf16_supported()
    if mem_gb >= 70:
        bs,bs_d = (256,128) if model_size=="small" else (128,64)
        return {"bs":bs,"bs_dual":bs_d,"bf16":True,"fp16":False,"mem_gb":mem_gb,"gpu_name":name}
    if mem_gb >= 35:
        bs,bs_d = (128,64) if model_size=="small" else (64,32)
        return {"bs":bs,"bs_dual":bs_d,"bf16":bf16_ok,"fp16":not bf16_ok,"mem_gb":mem_gb,"gpu_name":name}
    if mem_gb >= 24:
        bs,bs_d = (96,48) if model_size=="small" else (48,24)
        return {"bs":bs,"bs_dual":bs_d,"bf16":bf16_ok,"fp16":not bf16_ok,"mem_gb":mem_gb,"gpu_name":name}
    if mem_gb >= 12:
        bs,bs_d = (64,32) if model_size=="small" else (32,16)
        return {"bs":bs,"bs_dual":bs_d,"bf16":bf16_ok,"fp16":not bf16_ok,"mem_gb":mem_gb,"gpu_name":name}
    bs,bs_d = (32,16) if model_size=="small" else (16,8)
    return {"bs":bs,"bs_dual":bs_d,"bf16":False,"fp16":True,"mem_gb":mem_gb,"gpu_name":name}


# ===========================================================================
# Statistics
# ===========================================================================

def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float,float]:
    from scipy.stats import norm
    if n == 0: return (0.0,0.0)
    z = norm.ppf(1.0 - alpha/2.0); p = k/n
    denom  = 1.0 + z*z/n
    center = (p + z*z/(2.0*n)) / denom
    half   = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return float(max(0.0,center-half)), float(min(1.0,center+half))


def bootstrap_accuracy_ci(correct: np.ndarray, n_bootstrap: int = 1000,
                           alpha: float = 0.05, seed: int = DEFAULT_SEED
                           ) -> Tuple[float,float,float]:
    rng = np.random.default_rng(seed); n = len(correct)
    if n == 0: return 0.0,0.0,0.0
    accs = np.array([correct[rng.integers(0,n,size=n)].mean() for _ in range(n_bootstrap)])
    return float(correct.mean()), float(np.quantile(accs,alpha/2)), float(np.quantile(accs,1-alpha/2))


def mcnemar_test(preds_a: np.ndarray, preds_b: np.ndarray,
                 labels: np.ndarray) -> Dict[str,float]:
    from scipy.stats import chi2
    correct_a = preds_a == labels; correct_b = preds_b == labels
    b = int(np.sum(correct_a & ~correct_b)); c = int(np.sum(~correct_a & correct_b))
    n_dis = b + c
    if n_dis == 0: stat,p = 0.0,1.0
    else:
        stat = (abs(b-c)-1)**2 / n_dis
        p    = 1.0 - float(chi2.cdf(stat, df=1))
    return {"statistic":float(stat),"p_value":float(p),"b":b,"c":c,
            "n_disagree":n_dis,"acc_a":float(correct_a.mean()),
            "acc_b":float(correct_b.mean()),
            "delta_b_minus_a":float(correct_b.mean()-correct_a.mean())}


# ===========================================================================
# Ledger
# ===========================================================================

class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = self._load()

    def _load(self) -> Dict[str,Any]:
        if self.path.exists():
            try: return json.loads(self.path.read_text())
            except Exception as e: logger.warning(f"Ledger unreadable ({e}); fresh start.")
        return {"runs":{}}

    def _save(self) -> None:
        if not is_main_process(): return
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2)); os.replace(tmp, self.path)

    def is_completed(self, rid: str) -> bool:
        return self.state["runs"].get(rid,{}).get("status") == "completed"

    def mark_started(self, rid: str, meta: Optional[Dict]=None) -> None:
        self.state["runs"].setdefault(rid,{}).update(
            {"status":"started","started_at":time.time(),"meta":meta or {}})
        self._save()

    def mark_completed(self, rid: str, result: Dict) -> None:
        self.state["runs"].setdefault(rid,{}).update(
            {"status":"completed","completed_at":time.time(),"result":result})
        self._save()

    def mark_failed(self, rid: str, err: str) -> None:
        self.state["runs"].setdefault(rid,{}).update(
            {"status":"failed","failed_at":time.time(),"error":err[:2000]})
        self._save()

    def get_path(self, rid: str, key: str) -> Optional[str]:
        return self.state["runs"].get(rid,{}).get(key)

    def set_path(self, rid: str, key: str, val: str) -> None:
        self.state["runs"].setdefault(rid,{})[key] = val; self._save()


# ===========================================================================
# Master CSV
# ===========================================================================

CSV_COLUMNS = [
    "run_id","timestamp","model","model_short","train_dataset","method","method_full","hyperparams",
    "epochs","batch_size","lr","seed","eval_dataset",
    "accuracy","accuracy_ci_lo","accuracy_ci_hi","n_correct","n_eval",
    "f1_entailment","f1_neutral","f1_contradiction",
    "entailment_pct","neutral_pct","contradiction_pct",
    "hans_overall","hans_overall_ci_lo","hans_overall_ci_hi",
    "hans_lexical_overlap","hans_lo_ci_lo","hans_lo_ci_hi",
    "hans_subsequence","hans_sub_ci_lo","hans_sub_ci_hi",
    "hans_constituent","hans_con_ci_lo","hans_con_ci_hi",
    "n_train","train_time_sec","eval_time_sec","gpu","precision",
]

def append_csv(csv_path: Path, row: Dict[str,Any]) -> None:
    if not is_main_process(): return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    full = {c: row.get(c,"") for c in CSV_COLUMNS}
    with open(csv_path,"a",newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file: w.writeheader()
        w.writerow(full); f.flush(); os.fsync(f.fileno())


# ===========================================================================
# Dataset loaders
# ===========================================================================

def _load_with_retry(loader, *args, max_retries: int = 4, **kwargs):
    last = None
    for attempt in range(max_retries):
        try: return loader(*args, **kwargs)
        except RuntimeError as e:
            if "Dataset scripts are no longer supported" in str(e): raise
            last = e
        except Exception as e: last = e
        if attempt < max_retries-1:
            wait = 2**attempt
            logger.warning(f"load attempt {attempt+1}/{max_retries} failed: {last}; retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"All {max_retries} load attempts failed; last={last!r}")


def load_snli_splits():
    ds = _load_with_retry(load_dataset, "stanfordnlp/snli")
    keep = lambda x: x["label"] in (0,1,2)
    return {k: ds[k].filter(keep) for k in ["train","validation","test"]}


def load_mnli_splits():
    ds = _load_with_retry(load_dataset, "nyu-mll/multi_nli")
    keep = lambda x: x["label"] in (0,1,2)
    return {
        "train":                  ds["train"].filter(keep),
        "validation":             ds["validation_matched"].filter(keep),
        "validation_mismatched":  ds["validation_mismatched"].filter(keep),
    }


_HANS_URL           = "https://raw.githubusercontent.com/tommccoy1/hans/master/heuristics_evaluation_set.txt"
_HANS_EXPECTED_ROWS = 30_000

def _hans_cache_path() -> Path:
    base = Path(os.environ.get("HF_HOME", str(Path.home()/".cache"/"huggingface")))
    d = base/"hans_local"; d.mkdir(parents=True, exist_ok=True)
    return d/"heuristics_evaluation_set.txt"

def _download_hans_tsv(dst: Path, max_retries: int = 4) -> None:
    import urllib.request
    last = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(_HANS_URL, headers={"User-Agent":"nli-debias-suite/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r: data = r.read()
            if len(data) < 1_000_000:
                raise RuntimeError(f"HANS download too small: {len(data)} bytes")
            tmp = dst.with_suffix(".tmp"); tmp.write_bytes(data); os.replace(tmp, dst)
            logger.info(f"Downloaded HANS to {dst} ({len(data)/1e6:.2f} MB)"); return
        except Exception as e:
            last = e
            if attempt < max_retries-1:
                wait = 2**attempt
                logger.warning(f"HANS download attempt {attempt+1} failed: {e}; retry in {wait}s")
                time.sleep(wait)
    raise RuntimeError(f"HANS download failed after {max_retries} attempts: {last!r}")

def _parse_hans_tsv(path: Path) -> Dataset:
    label_map = {"entailment":0,"non-entailment":1}
    rows: List[Dict[str,Any]] = []; bad = 0
    with open(path,"r",encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header): bad += 1; continue
            row = dict(zip(header,parts))
            lbl = row.get("gold_label","").strip()
            if lbl not in label_map: bad += 1; continue
            rows.append({"premise":row["sentence1"],"hypothesis":row["sentence2"],
                         "label":label_map[lbl],"heuristic":row["heuristic"],
                         "subcase":row.get("subcase",""),"template":row.get("template","")})
    if bad: logger.warning(f"HANS: skipped {bad} malformed lines")
    if len(rows) < _HANS_EXPECTED_ROWS-100:
        raise RuntimeError(f"HANS parse: only {len(rows)} rows (expected ~{_HANS_EXPECTED_ROWS})")
    return Dataset.from_list(rows)

def load_hans_validation() -> Dataset:
    cache = _hans_cache_path()
    if not cache.exists() or cache.stat().st_size < 1_000_000:
        _download_hans_tsv(cache)
    ds = _parse_hans_tsv(cache)
    logger.info(f"[hans] loaded {len(ds)} examples")
    return ds

def load_anli_train(rounds: Tuple[str,...] = ("r1","r2","r3")) -> Dataset:
    ds = _load_with_retry(load_dataset, "facebook/anli")
    parts = [ds[f"train_{r}"] for r in rounds if f"train_{r}" in ds]
    combined = concatenate_datasets(parts)
    drop = [c for c in combined.column_names if c not in ["premise","hypothesis","label"]]
    if drop: combined = combined.remove_columns(drop)
    return combined.filter(lambda x: x["label"] in (0,1,2))


# ===========================================================================
# FIX: normalize_columns — cast ClassLabel -> int64 to allow concatenation
# ===========================================================================

def normalize_columns(ds: Dataset) -> Dataset:
    """Keep only premise/hypothesis/label; cast ClassLabel label -> int64."""
    keep = ["premise","hypothesis","label"]
    drop = [c for c in ds.column_names if c not in keep]
    if drop:
        ds = ds.remove_columns(drop)
    # Cast ClassLabel to plain int64 so concatenate_datasets never complains
    if "label" in ds.features:
        feat = ds.features["label"]
        if isinstance(feat, ClassLabel):
            ds = ds.cast_column("label", Value("int64"))
    return ds


# ===========================================================================
# Contrastive Augmentation
# ===========================================================================

NEGATION_PATTERNS: List[Tuple[re.Pattern,str]] = [
    (re.compile(r"\bis\b",   re.I), "is not"),
    (re.compile(r"\bare\b",  re.I), "are not"),
    (re.compile(r"\bwas\b",  re.I), "was not"),
    (re.compile(r"\bwere\b", re.I), "were not"),
    (re.compile(r"\bdoes\b", re.I), "does not"),
    (re.compile(r"\bdo\b",   re.I), "do not"),
    (re.compile(r"\bdid\b",  re.I), "did not"),
    (re.compile(r"\bhas\b",  re.I), "has not"),
    (re.compile(r"\bhave\b", re.I), "have not"),
    (re.compile(r"\bhad\b",  re.I), "had not"),
    (re.compile(r"\bcan\b",  re.I), "cannot"),
    (re.compile(r"\bwill\b", re.I), "will not"),
    (re.compile(r"\bwould\b",re.I), "would not"),
    (re.compile(r"\bshould\b",re.I),"should not"),
]

ANTONYMS: Dict[str,str] = {
    "man":"woman","woman":"man","boy":"girl","girl":"boy",
    "tall":"short","short":"tall","big":"small","small":"big",
    "happy":"sad","sad":"happy","old":"young","young":"old",
    "inside":"outside","outside":"inside","open":"closed","closed":"open",
    "standing":"sitting","sitting":"standing","sleeping":"awake",
    "awake":"asleep","alive":"dead","dead":"alive",
    "wet":"dry","dry":"wet","hot":"cold","cold":"hot",
    "fast":"slow","slow":"fast","light":"dark","dark":"light",
    "full":"empty","empty":"full","win":"lose","lose":"win",
    "buy":"sell","sell":"buy","love":"hate","hate":"love",
    "white":"black","black":"white","rich":"poor","poor":"rich",
    "first":"last","last":"first","early":"late","late":"early",
    "near":"far","far":"near","above":"below","below":"above",
    "up":"down","down":"up","left":"right","right":"left",
    "easy":"hard","hard":"easy","clean":"dirty","dirty":"clean",
    "give":"take","take":"give","begin":"end","end":"begin",
    "found":"lost","lost":"found","true":"false","false":"true",
    "smile":"frown","frown":"smile","loud":"quiet","quiet":"loud",
    "indoor":"outdoor","outdoor":"indoor",
}

NUMBERS_SWAP: Dict[str,str] = {
    "one":"two","two":"three","three":"four","four":"five","five":"six",
    "single":"multiple","alone":"together","together":"alone",
    "few":"many","many":"few","none":"many",
}

QUANTIFIERS_SWAP: Dict[str,str] = {
    "everyone":"no one","everybody":"nobody",
    "someone":"no one","somebody":"nobody",
    "always":"never","every":"no",
}

def _try_negate(h: str) -> Optional[str]:
    for pat,repl in NEGATION_PATTERNS:
        if pat.search(h): return pat.sub(repl, h, count=1)
    return None

def _retain_case(orig: str, new: str) -> str:
    return new[:1].upper()+new[1:] if (orig and orig[0].isupper()) else new

def _try_antonym(h: str, rng: random.Random) -> Optional[str]:
    tokens = re.split(r"(\W+)", h)
    idxs   = [i for i,t in enumerate(tokens) if t and t.isalpha() and t.lower() in ANTONYMS]
    if not idxs: return None
    rng.shuffle(idxs); i = idxs[0]
    tokens[i] = _retain_case(tokens[i], ANTONYMS[tokens[i].lower()])
    return "".join(tokens)

def _try_quantifier(h: str) -> Optional[str]:
    for q,anti in sorted(QUANTIFIERS_SWAP.items(), key=lambda x: -len(x[0])):
        m = re.search(rf"\b{re.escape(q)}\b", h, flags=re.I)
        if m: return h[:m.start()] + _retain_case(m.group(0), anti) + h[m.end():]
    return None

def _try_number(h: str) -> Optional[str]:
    for n,alt in NUMBERS_SWAP.items():
        m = re.search(rf"\b{re.escape(n)}\b", h, flags=re.I)
        if m: return h[:m.start()] + _retain_case(m.group(0), alt) + h[m.end():]
    return None

def generate_contrastive_examples(base: Dataset, target_n: int,
                                   seed: int = DEFAULT_SEED) -> Dataset:
    """Deterministic high-overlap CONTRADICTIONS from entailment pairs.
    Output label column is plain int64 (compatible with ClassLabel-cast base)."""
    rng   = random.Random(seed)
    base  = normalize_columns(base)   # ensures int64 labels
    labels_list = base["label"]
    entail_idx  = [i for i,lbl in enumerate(labels_list) if lbl == 0]
    rng.shuffle(entail_idx)
    premises, hypotheses = base["premise"], base["hypothesis"]
    new_p, new_h, new_l  = [], [], []
    counts = {"negation":0,"antonym":0,"quantifier":0,"number":0}
    for idx in entail_idx:
        if len(new_p) >= target_n: break
        p, h = premises[idx], hypotheses[idx]
        if not h or not p: continue
        order = ["negation","antonym","quantifier","number"]; rng.shuffle(order)
        produced = used = None
        for s in order:
            if   s=="negation":   produced = _try_negate(h)
            elif s=="antonym":    produced = _try_antonym(h, rng)
            elif s=="quantifier": produced = _try_quantifier(h)
            elif s=="number":     produced = _try_number(h)
            if produced and produced.strip().lower() != h.strip().lower():
                used = s; break
            produced = None
        if produced:
            new_p.append(p); new_h.append(produced); new_l.append(2)
            counts[used] += 1
    logger.info(f"[contrastive] generated {len(new_p)}/{target_n}; by strategy: {counts}")
    return Dataset.from_dict({"premise":new_p,"hypothesis":new_h,"label":new_l})


# ===========================================================================
# Tokenization & dual collator
# ===========================================================================

def tokenize_pair_fn(tokenizer, hyp_only: bool = False, max_len: int = MAX_LEN):
    def _fn(examples):
        if hyp_only:
            out = tokenizer(examples["hypothesis"], truncation=True, max_length=max_len)
        else:
            out = tokenizer(examples["premise"], examples["hypothesis"],
                            truncation=True, max_length=max_len)
        out["labels"] = examples["label"]
        return out
    return _fn

def tokenize_dual_fn(tokenizer, max_len: int = MAX_LEN):
    def _fn(examples):
        full = tokenizer(examples["premise"], examples["hypothesis"],
                         truncation=True, max_length=max_len)
        hyp  = tokenizer(examples["hypothesis"], truncation=True, max_length=max_len)
        out  = {"input_ids":full["input_ids"],"attention_mask":full["attention_mask"],
                "hyp_input_ids":hyp["input_ids"],"hyp_attention_mask":hyp["attention_mask"],
                "labels":examples["label"]}
        if "token_type_ids" in full: out["token_type_ids"] = full["token_type_ids"]
        return out
    return _fn

class DualInputCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8):
        self.tok = tokenizer; self.pmof = pad_to_multiple_of
    def __call__(self, features):
        full_feats, hyp_feats, labels = [], [], []
        has_tti = "token_type_ids" in features[0]
        for f in features:
            ent = {"input_ids":f["input_ids"],"attention_mask":f["attention_mask"]}
            if has_tti: ent["token_type_ids"] = f["token_type_ids"]
            full_feats.append(ent)
            hyp_feats.append({"input_ids":f["hyp_input_ids"],"attention_mask":f["hyp_attention_mask"]})
            labels.append(f["labels"])
        full_p = self.tok.pad(full_feats, padding=True, pad_to_multiple_of=self.pmof, return_tensors="pt")
        hyp_p  = self.tok.pad(hyp_feats,  padding=True, pad_to_multiple_of=self.pmof, return_tensors="pt")
        out = {"input_ids":full_p["input_ids"],"attention_mask":full_p["attention_mask"],
               "hyp_input_ids":hyp_p["input_ids"],"hyp_attention_mask":hyp_p["attention_mask"],
               "labels":torch.tensor(labels, dtype=torch.long)}
        if has_tti: out["token_type_ids"] = full_p["token_type_ids"]
        return out


# ===========================================================================
# BiasAwareTrainer  (ce / dfl / poe / ensemble / conf_penalty)
# ===========================================================================

class BiasAwareTrainer(Trainer):
    """
    Supported debias_method values:
      "ce"           — plain cross-entropy (label_smoothing via HF arg)
      "dfl"          — Debiased Focal Loss (Karimi Mahabadi 2020 canonical)
      "poe"          — Product of Experts (Clark et al. 2019)
      "ensemble"     — Residual fitting (He et al. 2019)
      "conf_penalty" — Confidence Penalty (Pereyra et al. 2017)
                       L = CE - beta * H(p)   [maximises entropy -> reduces overconfidence]
                       No bias model required.
    """
    def __init__(self, *args, bias_model=None, debias_method: str = "ce",
                 dfl_gamma: float = 2.0, ensemble_alpha: float = 0.5,
                 poe_alpha: float = 0.5, conf_penalty_beta: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias_model         = bias_model
        self.debias_method      = debias_method
        self.dfl_gamma          = dfl_gamma
        self.ensemble_alpha     = ensemble_alpha
        self.poe_alpha          = poe_alpha
        self.conf_penalty_beta  = conf_penalty_beta
        if self.bias_model is not None:
            self.bias_model.eval()
            for p in self.bias_model.parameters(): p.requires_grad_(False)

    def _bias_logits(self, hyp_ids, hyp_mask, target_device):
        bdev = next(self.bias_model.parameters()).device
        with torch.no_grad():
            out = self.bias_model(input_ids=hyp_ids.to(bdev), attention_mask=hyp_mask.to(bdev))
        return out.logits.to(target_device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels   = inputs.pop("labels")
        hyp_ids  = inputs.pop("hyp_input_ids",  None)
        hyp_mask = inputs.pop("hyp_attention_mask", None)
        outputs  = model(**inputs)
        logits   = outputs.logits

        if self.debias_method == "ce" or (self.bias_model is None
                                          and self.debias_method not in ("conf_penalty",)):
            loss = F.cross_entropy(logits, labels)

        elif self.debias_method == "dfl":
            if DFL_USE_CANONICAL:
                bL     = self._bias_logits(hyp_ids, hyp_mask, logits.device)
                p_B    = F.softmax(bL, dim=-1)
                p_B_t  = p_B.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(0.0,1.0)
                weight = (1.0 - p_B_t).pow(self.dfl_gamma)
                log_p_M_t = F.log_softmax(logits,dim=-1).gather(1,labels.unsqueeze(1)).squeeze(1)
                loss   = -(weight * log_p_M_t).mean()
            else:
                p_t = F.softmax(logits,dim=-1).gather(1,labels.unsqueeze(1)).squeeze(1).clamp(1e-8,1-1e-8)
                a,g = DFL_PAPER_ALPHA, self.dfl_gamma
                loss = (-(1-a)*(1-p_t)**g*torch.log(p_t) - a*p_t**g*torch.log(1-p_t)).mean()

        elif self.debias_method == "poe":
            bL       = self._bias_logits(hyp_ids, hyp_mask, logits.device)
            log_p_M  = F.log_softmax(logits, dim=-1)
            log_p_B  = F.log_softmax(bL,     dim=-1)
            log_ens  = (1-self.poe_alpha)*log_p_M + self.poe_alpha*log_p_B
            log_ens  = log_ens - torch.logsumexp(log_ens, dim=-1, keepdim=True)
            loss     = F.nll_loss(log_ens, labels)

        elif self.debias_method == "ensemble":
            bL   = self._bias_logits(hyp_ids, hyp_mask, logits.device)
            loss = F.cross_entropy(logits - self.ensemble_alpha*bL, labels)

        elif self.debias_method == "conf_penalty":
            # L = CE(logits, y) - beta * H(softmax(logits))
            # Penalises peaked distributions; encourages uncertainty on hard examples.
            ce_loss = F.cross_entropy(logits, labels)
            p       = F.softmax(logits, dim=-1).clamp(min=1e-8)
            entropy = -(p * p.log()).sum(dim=-1).mean()   # H(p), >= 0
            loss    = ce_loss - self.conf_penalty_beta * entropy

        else:
            raise ValueError(f"Unknown debias_method: {self.debias_method}")

        return (loss, outputs) if return_outputs else loss


# ===========================================================================
# Evaluation
# ===========================================================================

@torch.no_grad()
def _predict_batched(model, ds_tokenized, tokenizer, batch_size: int,
                     device: str) -> Tuple[np.ndarray,np.ndarray]:
    model.eval()
    feat_keys = ["input_ids","attention_mask"]
    if "token_type_ids" in ds_tokenized.column_names: feat_keys.append("token_type_ids")
    coll     = DataCollatorWithPadding(tokenizer)
    feats_list = ds_tokenized.select_columns(feat_keys).to_list()
    n = len(feats_list)
    preds_c, logits_c = [], []
    for start in range(0, n, batch_size):
        batch = coll(feats_list[start:start+batch_size])
        batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
        out   = model(**batch)
        lg    = out.logits.detach()
        preds_c.append(lg.argmax(-1).cpu().numpy())
        logits_c.append(lg.float().cpu().numpy())
    preds  = np.concatenate(preds_c,  axis=0) if preds_c  else np.empty(0, dtype=np.int64)
    logits = np.concatenate(logits_c, axis=0) if logits_c else np.empty((0,NUM_LABELS), dtype=np.float32)
    return preds, logits


def evaluate_indomain(model, tokenizer, raw_ds: Dataset, *,
                       hyp_only: bool=False, batch_size: int=128,
                       device: str="cuda") -> Dict[str,Any]:
    raw_ds = normalize_columns(raw_ds)
    tok_fn = tokenize_pair_fn(tokenizer, hyp_only=hyp_only)
    ds     = raw_ds.map(tok_fn, batched=True,
                        remove_columns=[c for c in raw_ds.column_names if c!="label"])
    labels = np.array(ds["label"], dtype=np.int64)
    preds, logits = _predict_batched(model, ds, tokenizer, batch_size, device)
    correct = (preds==labels).astype(np.int64)
    acc  = float(correct.mean()) if len(correct) else 0.0
    n_c  = int(correct.sum()); n = len(preds)
    ci_lo,ci_hi = wilson_ci(n_c,n)
    _,_,f1,_ = precision_recall_fscore_support(labels,preds,average=None,labels=[0,1,2],zero_division=0)
    pct = lambda v: 100.0*float((preds==v).sum())/n if n else 0.0
    return {"accuracy":acc,"accuracy_ci_lo":ci_lo,"accuracy_ci_hi":ci_hi,
            "n_correct":n_c,"n_eval":n,
            "f1_entailment":float(f1[0]),"f1_neutral":float(f1[1]),"f1_contradiction":float(f1[2]),
            "entailment_pct":pct(0),"neutral_pct":pct(1),"contradiction_pct":pct(2),
            "_preds":preds,"_logits":logits,"_labels":labels}


def evaluate_hans(model, tokenizer, hans_ds: Dataset, *,
                   hyp_only: bool=False, batch_size: int=128,
                   device: str="cuda") -> Dict[str,Any]:
    keep_cols = ["heuristic","label"]
    drop = [c for c in hans_ds.column_names if c not in keep_cols+["premise","hypothesis"]]
    hd   = hans_ds.remove_columns(drop) if drop else hans_ds
    tok_fn = tokenize_pair_fn(tokenizer, hyp_only=hyp_only)
    ds     = hd.map(tok_fn, batched=True,
                    remove_columns=[c for c in hd.column_names if c not in keep_cols])
    labels_bin = np.array(ds["label"], dtype=np.int64)
    heuristics = list(ds["heuristic"])
    preds_3way, logits = _predict_batched(model, ds, tokenizer, batch_size, device)
    preds_bin = (preds_3way!=0).astype(np.int64)
    correct   = (preds_bin==labels_bin).astype(np.int64)
    overall   = float(correct.mean()) if len(correct) else 0.0
    n_total   = len(preds_3way)
    ci_lo,ci_hi = wilson_ci(int(correct.sum()), n_total)
    per_h = {}
    for hn in ["lexical_overlap","subsequence","constituent"]:
        idxs = np.array([i for i,h in enumerate(heuristics) if h==hn], dtype=np.int64)
        if len(idxs)==0: per_h[hn]=(None,None,None,0); continue
        c = correct[idxs]; acc = float(c.mean())
        lo,hi = wilson_ci(int(c.sum()),len(c))
        per_h[hn] = (acc,lo,hi,len(c))
    pct = lambda v: 100.0*float((preds_3way==v).sum())/n_total if n_total else 0.0
    return {
        "hans_overall":overall,"hans_overall_ci_lo":ci_lo,"hans_overall_ci_hi":ci_hi,
        "hans_lexical_overlap":per_h["lexical_overlap"][0],
        "hans_lo_ci_lo":per_h["lexical_overlap"][1],"hans_lo_ci_hi":per_h["lexical_overlap"][2],
        "hans_subsequence":per_h["subsequence"][0],
        "hans_sub_ci_lo":per_h["subsequence"][1],"hans_sub_ci_hi":per_h["subsequence"][2],
        "hans_constituent":per_h["constituent"][0],
        "hans_con_ci_lo":per_h["constituent"][1],"hans_con_ci_hi":per_h["constituent"][2],
        "entailment_pct":pct(0),"neutral_pct":pct(1),"contradiction_pct":pct(2),
        "n_eval":n_total,
        "_preds_3way":preds_3way,"_preds_binary":preds_bin,
        "_labels_binary":labels_bin,"_heuristics":np.array(heuristics,dtype="<U24"),
        "_logits":logits,
    }


# ===========================================================================
# Memory helpers
# ===========================================================================

def free_memory(*objs) -> None:
    for o in objs:
        try: del o
        except Exception: pass
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ===========================================================================
# ExperimentSpec
# ===========================================================================

@dataclass
class ExperimentSpec:
    run_id:             str
    model_checkpoint:   str
    model_short:        str
    train_dataset:      str
    method:             str
    method_full:        str
    epochs:             int   = 3
    batch_size:         int   = 32
    lr:                 float = 2e-5
    weight_decay:       float = 0.01
    warmup_ratio:       float = 0.1
    label_smoothing:    float = 0.0
    dfl_gamma:          float = 2.0
    ensemble_alpha:     float = 0.5
    poe_alpha:          float = 0.5
    conf_penalty_beta:  float = 0.1
    anli_ratio:         float = 0.20
    aug_target_n:       int   = 0
    bias_model_path:    Optional[str] = None
    fp16:               bool  = False
    bf16:               bool  = True
    seed:               int   = DEFAULT_SEED

    def hparams_str(self) -> str:
        parts = [f"epochs={self.epochs}",f"bs={self.batch_size}",f"lr={self.lr}"]
        if self.label_smoothing > 0:   parts.append(f"ls={self.label_smoothing}")
        if self.method == "dfl":       parts.append(f"gamma={self.dfl_gamma}")
        if self.method == "ensemble":  parts.append(f"alpha={self.ensemble_alpha}")
        if self.method == "poe":       parts.append(f"alpha={self.poe_alpha}")
        if self.method == "conf_penalty": parts.append(f"beta={self.conf_penalty_beta}")
        if self.method == "anli_aug":  parts.append(f"anli_ratio={self.anli_ratio}")
        if self.aug_target_n > 0:      parts.append(f"aug_n={self.aug_target_n}")
        return ";".join(parts)


# ===========================================================================
# Train-set construction
# ===========================================================================

def build_train_dataset(spec: ExperimentSpec, base_train: Dataset,
                         seed: int = DEFAULT_SEED) -> Dataset:
    # Always normalize base first — casts ClassLabel -> int64
    base_train = normalize_columns(base_train)
    rng = random.Random(seed)

    if spec.method in ("baseline","hyp_only","label_smooth",
                       "ensemble","poe","dfl","conf_penalty"):
        return base_train

    if spec.method == "anli_aug":
        anli  = normalize_columns(load_anli_train())
        n_base = len(base_train)
        n_anli = int(round(0.25 * n_base))
        if len(anli) > n_anli:
            idx = list(range(len(anli))); rng.shuffle(idx)
            anli = anli.select(idx[:n_anli])
        else:
            logger.warning(f"ANLI has {len(anli)}, requested {n_anli}.")
        merged = concatenate_datasets([base_train, anli]).shuffle(seed=seed)
        logger.info(f"[anli_aug] base={n_base} + anli={len(anli)} => {len(merged)}")
        return merged

    if spec.method in ("contrastive_aug","aggressive_aug"):
        contrastive = generate_contrastive_examples(base_train, spec.aug_target_n, seed=seed)
        # Both datasets now have int64 labels — safe to concatenate
        merged = concatenate_datasets([base_train, contrastive]).shuffle(seed=seed)
        logger.info(f"[{spec.method}] base={len(base_train)} + aug={len(contrastive)} "
                    f"=> {len(merged)} ({100*len(contrastive)/len(merged):.1f}% aug)")
        return merged

    raise ValueError(f"Unknown method: {spec.method}")


def get_eval_datasets(train_dataset: str) -> Tuple[Dataset,Dataset,str]:
    if train_dataset == "snli":
        s = load_snli_splits()
        return s["test"], load_hans_validation(), "snli_test"
    if train_dataset == "mnli":
        m = load_mnli_splits()
        return m["validation"], load_hans_validation(), "mnli_val_matched"
    raise ValueError(train_dataset)


# ===========================================================================
# Single-experiment runner
# ===========================================================================

def _detect_resume_ckpt(out_dir: Path) -> Optional[str]:
    if not out_dir.exists(): return None
    cks = sorted(
        [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else -1)
    return str(cks[-1]) if cks else None

def _cleanup_intermediate_checkpoints(out_dir: Path) -> None:
    if not is_main_process() or not out_dir.exists(): return
    for ck in out_dir.iterdir():
        if ck.is_dir() and ck.name.startswith("checkpoint-"):
            shutil.rmtree(ck, ignore_errors=True)

def _save_loss_history(trainer, out_dir: Path) -> None:
    if not is_main_process(): return
    try:
        hist = [{"step":x.get("step"),"epoch":x.get("epoch"),"loss":x.get("loss"),
                 "learning_rate":x.get("learning_rate")}
                for x in trainer.state.log_history if "loss" in x]
        (out_dir/"loss_history.json").write_text(json.dumps(hist, indent=2))
    except Exception as e: logger.warning(f"loss_history save failed: {e}")


def run_experiment(spec: ExperimentSpec, base_train: Dataset, output_root: Path,
                   csv_path: Path, ledger: Ledger, bias_model_cache: Dict[str,Any],
                   device: str = "cuda") -> Dict[str,Any]:
    if ledger.is_completed(spec.run_id):
        logger.info(f"[skip] {spec.run_id} already completed."); return {"status":"skipped"}

    setup_determinism(spec.seed)
    ledger.mark_started(spec.run_id, meta=asdict(spec))
    out_dir = output_root / spec.run_id
    if is_main_process(): out_dir.mkdir(parents=True, exist_ok=True)

    gpu_props = (torch.cuda.get_device_properties(0).name if torch.cuda.is_available() else "cpu")
    precision = "bf16" if spec.bf16 else ("fp16" if spec.fp16 else "fp32")
    logger.info(f"=== START {spec.run_id} ===")
    logger.info(f"method={spec.method_full} | hp={spec.hparams_str()} | "
                f"gpu={gpu_props} | prec={precision} | world_size={world_size()}")

    model = trainer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(spec.model_checkpoint)
        train_ds  = build_train_dataset(spec, base_train, seed=spec.seed)
        n_train   = len(train_ds)

        needs_dual = spec.method in ("ensemble","poe","dfl")
        if needs_dual:
            tok_fn    = tokenize_dual_fn(tokenizer)
            train_tok = train_ds.map(tok_fn, batched=True,
                                     remove_columns=train_ds.column_names, desc="tokenize-dual")
            collator  = DualInputCollator(tokenizer)
        else:
            tok_fn    = tokenize_pair_fn(tokenizer, hyp_only=(spec.method=="hyp_only"))
            train_tok = train_ds.map(tok_fn, batched=True,
                                     remove_columns=train_ds.column_names, desc="tokenize")
            collator  = DataCollatorWithPadding(tokenizer)

        model = AutoModelForSequenceClassification.from_pretrained(
            spec.model_checkpoint, num_labels=NUM_LABELS)
        if torch.cuda.is_available(): model.to("cuda")

        bias_model = None
        if needs_dual:
            if not spec.bias_model_path or not Path(spec.bias_model_path).exists():
                raise RuntimeError(f"{spec.method} requires bias model at {spec.bias_model_path}. "
                                   f"Run hyp_only first.")
            cache_key = spec.bias_model_path
            if cache_key in bias_model_cache:
                bias_model = bias_model_cache[cache_key]
            else:
                bias_model = AutoModelForSequenceClassification.from_pretrained(
                    spec.bias_model_path, num_labels=NUM_LABELS)
                if torch.cuda.is_available(): bias_model.to("cuda")
                bias_model.eval()
                for p in bias_model.parameters(): p.requires_grad_(False)
                bias_model_cache[cache_key] = bias_model
            logger.info(f"[bias] loaded from {spec.bias_model_path}")

        ws = world_size()
        steps_per_epoch = max(1, math.ceil(n_train / max(1, spec.batch_size*ws)))
        total_steps  = steps_per_epoch * spec.epochs
        warmup_steps = max(1, int(spec.warmup_ratio * total_steps))
        save_steps   = max(500, steps_per_epoch)

        targs = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=spec.epochs,
            per_device_train_batch_size=spec.batch_size,
            per_device_eval_batch_size=max(2*spec.batch_size, 64),
            learning_rate=spec.lr,
            weight_decay=spec.weight_decay,
            warmup_steps=warmup_steps,
            label_smoothing_factor=spec.label_smoothing,
            logging_steps=200,
            save_strategy="steps", save_steps=save_steps, save_total_limit=1,
            eval_strategy="no",
            fp16=spec.fp16, bf16=spec.bf16,
            dataloader_num_workers=2, dataloader_pin_memory=True,
            report_to=[], seed=spec.seed, data_seed=spec.seed,
            remove_unused_columns=False if needs_dual else True,
            ddp_find_unused_parameters=False,
        )

        trainer_kwargs = dict(model=model, args=targs,
                              train_dataset=train_tok, data_collator=collator)
        if _TRAINER_HAS_PROCESSING_CLASS: trainer_kwargs["processing_class"] = tokenizer
        elif _TRAINER_HAS_TOKENIZER:      trainer_kwargs["tokenizer"]         = tokenizer

        if   spec.method == "dfl":
            trainer = BiasAwareTrainer(**trainer_kwargs, bias_model=bias_model,
                                       debias_method="dfl", dfl_gamma=spec.dfl_gamma)
        elif spec.method == "poe":
            trainer = BiasAwareTrainer(**trainer_kwargs, bias_model=bias_model,
                                       debias_method="poe", poe_alpha=spec.poe_alpha)
        elif spec.method == "ensemble":
            trainer = BiasAwareTrainer(**trainer_kwargs, bias_model=bias_model,
                                       debias_method="ensemble", ensemble_alpha=spec.ensemble_alpha)
        elif spec.method == "conf_penalty":
            trainer = BiasAwareTrainer(**trainer_kwargs, debias_method="conf_penalty",
                                       conf_penalty_beta=spec.conf_penalty_beta)
        else:
            trainer = BiasAwareTrainer(**trainer_kwargs, debias_method="ce")

        resume = _detect_resume_ckpt(out_dir)
        if resume: logger.info(f"[resume] continuing from {resume}")
        t0 = time.time()
        trainer.train(resume_from_checkpoint=resume)
        train_time = time.time() - t0
        logger.info(f"[train] done in {train_time:.1f}s ({n_train/train_time:.0f} ex/s)")

        final_dir = out_dir/"final"
        trainer.save_model(str(final_dir))
        if is_main_process():
            try: tokenizer.save_pretrained(str(final_dir))
            except Exception as e: logger.warning(f"tokenizer save: {e}")
        _save_loss_history(trainer, out_dir)
        ledger.set_path(spec.run_id, "final_dir", str(final_dir))
        barrier()
        free_memory(trainer); trainer = None

        eval_model = model; eval_model.eval()
        in_test, hans_ds, in_name = get_eval_datasets(spec.train_dataset)

        t1 = time.time()
        in_metrics = evaluate_indomain(eval_model, tokenizer, in_test,
                                        hyp_only=(spec.method=="hyp_only"),
                                        batch_size=256, device=device)
        in_time = time.time() - t1

        t2 = time.time()
        hans_metrics = evaluate_hans(eval_model, tokenizer, hans_ds,
                                      hyp_only=(spec.method=="hyp_only"),
                                      batch_size=256, device=device)
        hans_time = time.time() - t2

        if is_main_process():
            try:
                np.savez_compressed(
                    out_dir/"predictions.npz",
                    indomain_preds=in_metrics["_preds"],
                    indomain_labels=in_metrics["_labels"],
                    indomain_logits=in_metrics["_logits"],
                    hans_preds_3way=hans_metrics["_preds_3way"],
                    hans_preds_binary=hans_metrics["_preds_binary"],
                    hans_labels_binary=hans_metrics["_labels_binary"],
                    hans_heuristics=hans_metrics["_heuristics"],
                    hans_logits=hans_metrics["_logits"],
                )
            except Exception as e: logger.warning(f"predictions save: {e}")

        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        common = {
            "run_id":spec.run_id,"timestamp":ts,
            "model":spec.model_checkpoint,"model_short":spec.model_short,
            "train_dataset":spec.train_dataset,"method":spec.method,
            "method_full":spec.method_full,"hyperparams":spec.hparams_str(),
            "epochs":spec.epochs,"batch_size":spec.batch_size,
            "lr":spec.lr,"seed":spec.seed,
            "n_train":n_train,"train_time_sec":round(train_time,2),
            "gpu":gpu_props,"precision":precision,
        }
        in_row = dict(common); in_row.update({
            "eval_dataset":in_name,
            "accuracy":round(in_metrics["accuracy"],6),
            "accuracy_ci_lo":round(in_metrics["accuracy_ci_lo"],6),
            "accuracy_ci_hi":round(in_metrics["accuracy_ci_hi"],6),
            "n_correct":in_metrics["n_correct"],"n_eval":in_metrics["n_eval"],
            "f1_entailment":round(in_metrics["f1_entailment"],6),
            "f1_neutral":round(in_metrics["f1_neutral"],6),
            "f1_contradiction":round(in_metrics["f1_contradiction"],6),
            "entailment_pct":round(in_metrics["entailment_pct"],4),
            "neutral_pct":round(in_metrics["neutral_pct"],4),
            "contradiction_pct":round(in_metrics["contradiction_pct"],4),
            "eval_time_sec":round(in_time,2),
        })
        append_csv(csv_path, in_row)

        hans_row = dict(common); hans_row.update({
            "eval_dataset":"hans",
            "accuracy":round(hans_metrics["hans_overall"],6),
            "accuracy_ci_lo":round(hans_metrics["hans_overall_ci_lo"],6),
            "accuracy_ci_hi":round(hans_metrics["hans_overall_ci_hi"],6),
            "n_eval":hans_metrics["n_eval"],
            "hans_overall":round(hans_metrics["hans_overall"],6),
            "hans_overall_ci_lo":round(hans_metrics["hans_overall_ci_lo"],6),
            "hans_overall_ci_hi":round(hans_metrics["hans_overall_ci_hi"],6),
            "hans_lexical_overlap":_r(hans_metrics["hans_lexical_overlap"]),
            "hans_lo_ci_lo":_r(hans_metrics["hans_lo_ci_lo"]),
            "hans_lo_ci_hi":_r(hans_metrics["hans_lo_ci_hi"]),
            "hans_subsequence":_r(hans_metrics["hans_subsequence"]),
            "hans_sub_ci_lo":_r(hans_metrics["hans_sub_ci_lo"]),
            "hans_sub_ci_hi":_r(hans_metrics["hans_sub_ci_hi"]),
            "hans_constituent":_r(hans_metrics["hans_constituent"]),
            "hans_con_ci_lo":_r(hans_metrics["hans_con_ci_lo"]),
            "hans_con_ci_hi":_r(hans_metrics["hans_con_ci_hi"]),
            "entailment_pct":round(hans_metrics["entailment_pct"],4),
            "neutral_pct":round(hans_metrics["neutral_pct"],4),
            "contradiction_pct":round(hans_metrics["contradiction_pct"],4),
            "eval_time_sec":round(hans_time,2),
        })
        append_csv(csv_path, hans_row)
        _cleanup_intermediate_checkpoints(out_dir)

        ind_lo = in_metrics["accuracy_ci_lo"]*100; ind_hi = in_metrics["accuracy_ci_hi"]*100
        h_lo   = hans_metrics["hans_overall_ci_lo"]*100; h_hi = hans_metrics["hans_overall_ci_hi"]*100
        logger.info(
            f"=== DONE {spec.run_id} ===\n"
            f"  In-domain ({in_name}): {in_metrics['accuracy']*100:.2f}% [{ind_lo:.2f},{ind_hi:.2f}] 95%CI\n"
            f"  HANS overall:          {hans_metrics['hans_overall']*100:.2f}% [{h_lo:.2f},{h_hi:.2f}] 95%CI\n"
            f"  HANS lex/sub/con:      "
            f"{_pct(hans_metrics['hans_lexical_overlap'])} / "
            f"{_pct(hans_metrics['hans_subsequence'])} / "
            f"{_pct(hans_metrics['hans_constituent'])}\n"
            f"  Entail bias on HANS:   {hans_metrics['entailment_pct']:.1f}%\n"
            f"  Train: {train_time:.0f}s | Eval: {in_time+hans_time:.0f}s"
        )

        result = {"indomain_accuracy":in_metrics["accuracy"],
                  "hans_overall":hans_metrics["hans_overall"],
                  "entailment_pct_hans":hans_metrics["entailment_pct"],
                  "train_time_sec":train_time, "final_dir":str(final_dir)}
        ledger.mark_completed(spec.run_id, result)
        return result

    except Exception as e:
        tb = traceback.format_exc()
        logger.exception(f"[FAIL] {spec.run_id}")
        ledger.mark_failed(spec.run_id, tb)
        return {"status":"failed","error":str(e)}
    finally:
        free_memory(trainer, model)


def _r(v): return round(float(v),6) if v is not None else ""
def _pct(v): return f"{v*100:.2f}%" if v is not None else "n/a"


# ===========================================================================
# Standard 11-method matrix  (+ conf_penalty)
# ===========================================================================

def standard_method_matrix(
    model_checkpoint: str, model_short: str, train_dataset: str,
    n_train_estimate: int, output_root: Path,
    seed: int = DEFAULT_SEED,
    per_device_bs: int = 32, per_device_bs_dual: int = 16,
    epochs_default: int = 3,
    contrastive_n: int = 150_000, aggressive_pct: float = 0.30,
    fp16: bool = False, bf16: bool = True,
) -> List[ExperimentSpec]:
    base_id          = f"{model_short}_{train_dataset}"
    hyp_only_run_id  = f"{base_id}_hyp_only"
    hyp_only_final   = str(output_root / hyp_only_run_id / "final")
    aggressive_n     = int(round(aggressive_pct * n_train_estimate))
    common = dict(model_checkpoint=model_checkpoint, model_short=model_short,
                  train_dataset=train_dataset, seed=seed, fp16=fp16, bf16=bf16)
    return [
        ExperimentSpec(run_id=hyp_only_run_id, method="hyp_only",
            method_full="Hypothesis-Only",
            epochs=epochs_default, batch_size=per_device_bs, **common),
        ExperimentSpec(run_id=f"{base_id}_baseline", method="baseline",
            method_full="Baseline (P+H)",
            epochs=epochs_default, batch_size=per_device_bs, **common),
        ExperimentSpec(run_id=f"{base_id}_label_smooth", method="label_smooth",
            method_full="Label Smoothing (eps=0.15)",
            epochs=epochs_default, batch_size=per_device_bs,
            label_smoothing=0.15, **common),
        ExperimentSpec(run_id=f"{base_id}_ensemble", method="ensemble",
            method_full="Ensemble Debiasing (alpha=0.5)",
            epochs=epochs_default, batch_size=per_device_bs_dual,
            ensemble_alpha=0.5, bias_model_path=hyp_only_final, **common),
        ExperimentSpec(run_id=f"{base_id}_poe", method="poe",
            method_full="Product-of-Experts (alpha=0.5)",
            epochs=epochs_default, batch_size=per_device_bs_dual,
            poe_alpha=0.5, bias_model_path=hyp_only_final, **common),
        ExperimentSpec(run_id=f"{base_id}_dfl_g3_e1", method="dfl",
            method_full="DFL gamma=3.0 e=1",
            epochs=1, batch_size=per_device_bs_dual,
            dfl_gamma=3.0, bias_model_path=hyp_only_final, **common),
        ExperimentSpec(run_id=f"{base_id}_dfl_g2_e2", method="dfl",
            method_full="DFL gamma=2.0 e=2",
            epochs=2, batch_size=per_device_bs_dual,
            dfl_gamma=2.0, bias_model_path=hyp_only_final, **common),
        ExperimentSpec(run_id=f"{base_id}_anli_aug", method="anli_aug",
            method_full="Adversarial Training (80%-20% ANLI)",
            epochs=epochs_default, batch_size=per_device_bs,
            anli_ratio=0.20, **common),
        ExperimentSpec(run_id=f"{base_id}_contrastive_aug", method="contrastive_aug",
            method_full="Contrastive Augmentation (150k, 5e)",
            epochs=5, batch_size=per_device_bs,
            aug_target_n=contrastive_n, **common),
        ExperimentSpec(run_id=f"{base_id}_aggressive_aug", method="aggressive_aug",
            method_full=f"Aggressive Augmentation ({int(aggressive_pct*100)}%)",
            epochs=epochs_default, batch_size=per_device_bs,
            aug_target_n=aggressive_n, **common),
        # NEW: Confidence Penalty (Pereyra et al. 2017)
        ExperimentSpec(run_id=f"{base_id}_conf_penalty", method="conf_penalty",
            method_full="Confidence Penalty (beta=0.1)",
            epochs=epochs_default, batch_size=per_device_bs,
            conf_penalty_beta=0.1, **common),
    ]
