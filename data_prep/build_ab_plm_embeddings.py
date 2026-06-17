#!/usr/bin/env python3
"""Stage B of the antibody-PLM embedding pipeline: per-residue variable-domain
embeddings from 5 antibody protein language models, cached like cache/esm2/.

Models (all verified to handle BOTH paired antibodies and nanobodies):

  name        dim   paired?  how a chain is embedded
  ---------   ----  -------  -------------------------------------------------
  antiberty   512   no       each V-domain alone (single-chain model)
  ablang1     768   no       heavy V-dom -> heavy model, light V-dom -> light model
  ablang2     480   yes      "H|L" paired forward; rows split per chain
  igbert      1024  yes      "H [SEP] L" paired forward; rows split per chain
  igt5        1024  yes      "H </s> L" paired forward; rows split per chain

Input: cache/ab_domains.json (data_prep/annotate_ab_domains.py) -> per-cid antibody
units, each {heavy, light?} with the V-domain seq + structure label_seq, row-aligned.

For the paired models a chain's embedding carries cross-chain context, so the
dedup/cache key includes BOTH chain seqs; for the single-chain models it is the
chain's own seq only. Output, per model (mirrors cache/esm2/):

  cache/ab_plm/<model>/<sha16>.pt    Tensor[L_vdom, D] float32  (one per unique (ctx, role))
  cache/ab_plm/<model>/manifest.json {cid: {"units": [{heavy:{hash,length,label_seq},
                                                        light:{...}|null}]}} + summary

Embedding row i of a stored tensor <-> that chain's label_seq[i] <-> the graph node
whose node_label_seq == that (identical join contract to the ESM2 cache).

Env: /home/psh/.conda/envs/abplm (transformers, sentencepiece, antiberty, ablang,
ablang2, torch). HF weights (IgBert/IgT5) download to ~/.cache/huggingface on first
use. Run (one or more models; parallelize by launching per-model srun jobs)::

    srun -p h100 --qos=cssb_h100 --gres=gpu:1 -c 8 --mem=32G -t 240 \
      /home/psh/.conda/envs/abplm/bin/python \
      /home/psh/MetaLearning/data_prep/build_ab_plm_embeddings.py --models igbert,igt5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

AB_DOMAINS_JSON = C.CACHE_DIR / "ab_domains.json"
AB_PLM_ROOT = C.CACHE_DIR / "ab_plm"

MODEL_DIM = {"antiberty": 512, "ablang1": 768, "ablang2": 480, "igbert": 1024, "igt5": 1024}
PAIRED_MODELS = {"ablang2", "igbert", "igt5"}
ALL_MODELS = list(MODEL_DIM)

# Per-chain residue cap. AbLang-1 has a fixed positional table of 160 (incl. the
# start/end tokens) -> max 158 residues; a longer chain overflows the embedding and
# triggers a (sticky, run-killing) CUDA device-side assert, so we skip it for this
# model only. AbLang-2 (rotary) / AntiBERTy (512) / IgBert / IgT5 have no such cap.
MODEL_MAX_LEN = {"ablang1": 158}


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


_STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def sanitize_ablang1(seq: str) -> str:
    """AbLang-1's vocab is the 20 standard AAs + mask '*' (no 'X'/unknown token), so a
    non-standard residue (our 'X') raises a KeyError. Map any non-standard residue to
    the mask token '*' (1 char -> 1 token, so row<->residue alignment is preserved)."""
    return "".join(c if c in _STD_AA else "*" for c in seq)


def chain_hash(model: str, role: str, heavy_seq: Optional[str], light_seq: Optional[str]) -> str:
    """Stable id for a stored per-chain tensor. Paired -> include partner context."""
    if model in PAIRED_MODELS:
        return sha16(f"{model}|{role}|{heavy_seq or ''}|{light_seq or ''}")
    own = heavy_seq if role == "heavy" else light_seq
    return sha16(f"{model}|{role}|{own or ''}")


# --------------------------------------------------------------------------- #
# Encoders. Each .encode(heavy_seq, light_seq|None) -> (heavy[Lh,D], light[Ll,D]|None),
# with rows aligned 1:1 to the V-domain residues (all special tokens stripped).
# --------------------------------------------------------------------------- #
class AntiBERTyEnc:
    dim = 512

    def __init__(self, device):
        from antiberty import AntiBERTyRunner
        self.r = AntiBERTyRunner()
        self.device = device

    def _emb(self, seq):
        out = self.r.embed([seq])[0]            # [L+2, 512] (CLS, residues, SEP)
        return out[1:-1].detach().to("cpu", torch.float32)

    def encode(self, heavy_seq, light_seq):
        h = self._emb(heavy_seq) if heavy_seq else None
        l = self._emb(light_seq) if light_seq else None
        return h, l


class AbLang1Enc:
    dim = 768

    def __init__(self, device):
        import ablang
        self.heavy = ablang.pretrained("heavy", device=device); self.heavy.freeze()
        self.light = ablang.pretrained("light", device=device); self.light.freeze()
        self.device = device

    def _emb(self, model, seq):
        rc = model([sanitize_ablang1(seq)], mode="rescoding")   # rc[0] = [L, 768], start/end stripped
        t = torch.as_tensor(rc[0], dtype=torch.float32)
        assert t.shape[0] == len(seq), f"ablang1 rows {t.shape[0]} != len {len(seq)}"
        return t

    def encode(self, heavy_seq, light_seq):
        h = self._emb(self.heavy, heavy_seq) if heavy_seq else None
        l = self._emb(self.light, light_seq) if light_seq else None
        return h, l


class AbLang2Enc:
    dim = 480

    def __init__(self, device):
        import ablang2
        self.m = ablang2.pretrained(model_to_use="ablang2-paired", random_init=False,
                                    device=device)
        self.device = device
        self.sep_id = self.m.tokenizer.aa_to_token["|"]      # separator token id (25)

    def encode(self, heavy_seq, light_seq):
        # AbLang2 paired input: "H|L"; nanobody/heavy-only: "H|". w_extra_tkns=False
        # drops the start/stop (<,>) tokens but KEEPS the "|" separator token, so the
        # row layout is  [heavy(lh)] [ "|" (1 row) ] [light(ll)]  (heavy always first).
        # -> heavy = rep[:lh], light = rep[lh+1 : lh+1+ll]  (skip the separator row).
        s = f"{heavy_seq or ''}|{light_seq or ''}"
        tok = self.m.tokenizer([s], pad=True, w_extra_tkns=False, device=self.device)
        with torch.no_grad():
            rep = self.m.AbRep(tok).last_hidden_states[0]   # [T, 480]
        rep = rep.detach().to("cpu", torch.float32)
        lh = len(heavy_seq) if heavy_seq else 0
        ll = len(light_seq) if light_seq else 0
        ids = tok["input_ids"][0] if isinstance(tok, dict) else tok[0]
        assert int(ids[lh]) == self.sep_id, (
            f"ablang2: token at heavy boundary {int(ids[lh])} != '|' id {self.sep_id}")
        h = rep[:lh] if lh else None
        l = rep[lh + 1:lh + 1 + ll] if ll else None
        return h, l


class _HFEnc:
    """Shared logic for IgBert (BERT) and IgT5 (T5 encoder).

    Both join chains with a separator token that is ALSO used as the auto-added
    terminal special token (IgBert [SEP], IgT5 </s>). The tokenizer's
    special_tokens_mask only flags the auto-added specials (leading [CLS] / trailing
    sep), NOT the separator we put in the input text -> that mid separator would be
    miscounted as a residue. So we split on the separator-token *positions* instead:
      paired : [<cls>?] heavy <sep> light <sep> [pad...]  -> 2 sep positions
      single : [<cls>?] heavy <sep>            [pad...]  -> 1 sep position
    `cls_offset` = 1 for IgBert (leading [CLS]), 0 for IgT5 (no BOS/CLS)."""
    dim = 1024

    def encode(self, heavy_seq, light_seq):
        parts = []
        if heavy_seq:
            parts.append(" ".join(heavy_seq))
        if light_seq:
            parts.append(" ".join(light_seq))
        s = f" {self.sep} ".join(parts)
        tok = self.tok.batch_encode_plus([s], add_special_tokens=True, padding=True,
                                         return_tensors="pt")
        ids = tok["input_ids"].to(self.device)
        mask = tok["attention_mask"].to(self.device)
        with torch.no_grad():
            rep = self.model(input_ids=ids, attention_mask=mask).last_hidden_state[0]
        rep = rep.detach().to("cpu", torch.float32)
        ids0 = tok["input_ids"][0]
        sep_pos = (ids0 == self.sep_id).nonzero(as_tuple=True)[0].tolist()
        lh = len(heavy_seq) if heavy_seq else 0
        ll = len(light_seq) if light_seq else 0
        off = self.cls_offset
        if lh and ll:
            assert len(sep_pos) >= 2, f"{self.name}: expected 2 separators, got {len(sep_pos)}"
            h = rep[off:sep_pos[0]]
            l = rep[sep_pos[0] + 1:sep_pos[1]]
        elif lh:
            assert len(sep_pos) >= 1, f"{self.name}: expected 1 separator, got {len(sep_pos)}"
            h = rep[off:sep_pos[0]]
            l = None
        else:                                         # light-only (rare)
            assert len(sep_pos) >= 1, f"{self.name}: expected 1 separator, got {len(sep_pos)}"
            h = None
            l = rep[off:sep_pos[0]]
        assert (h is None) == (lh == 0) and (l is None) == (ll == 0)
        assert (h is None or h.shape[0] == lh) and (l is None or l.shape[0] == ll), (
            f"{self.name}: row counts {None if h is None else h.shape[0]}/"
            f"{None if l is None else l.shape[0]} != {lh}/{ll}")
        return h, l


class IgBertEnc(_HFEnc):
    name = "igbert"
    sep = "[SEP]"
    cls_offset = 1                                # leading [CLS]

    def __init__(self, device):
        from transformers import BertModel, BertTokenizer
        self.tok = BertTokenizer.from_pretrained("Exscientia/IgBert", do_lower_case=False)
        self.sep_id = self.tok.sep_token_id
        self.model = BertModel.from_pretrained("Exscientia/IgBert",
                                               add_pooling_layer=False).eval().to(device)
        self.device = device


class IgT5Enc(_HFEnc):
    name = "igt5"
    sep = "</s>"
    cls_offset = 0                                # T5 has no BOS/CLS

    def __init__(self, device):
        from transformers import T5EncoderModel, T5Tokenizer
        self.tok = T5Tokenizer.from_pretrained("Exscientia/IgT5", do_lower_case=False)
        self.sep_id = self.tok.eos_token_id       # </s>
        self.model = T5EncoderModel.from_pretrained("Exscientia/IgT5").eval().to(device)
        self.device = device


ENCODERS = {"antiberty": AntiBERTyEnc, "ablang1": AbLang1Enc, "ablang2": AbLang2Enc,
            "igbert": IgBertEnc, "igt5": IgT5Enc}


# --------------------------------------------------------------------------- #
# Build one model's cache.
# --------------------------------------------------------------------------- #
def build_model(model: str, domains: dict, device: str, overwrite: bool) -> None:
    out = AB_PLM_ROOT / model
    out.mkdir(parents=True, exist_ok=True)
    dim = MODEL_DIM[model]

    # 1) assemble manifest (hashes) + the set of unique forward-pass contexts.
    manifest: dict = {}
    work: Dict[str, Tuple[Optional[str], Optional[str]]] = {}  # ctx_key -> (heavy_seq, light_seq)
    max_len = MODEL_MAX_LEN.get(model)
    n_skipped_len = 0

    def entry(role, dom, hseq, lseq):
        nonlocal n_skipped_len
        seq = dom["seq"]
        base = {"length": len(seq), "label_seq": dom["label_seq"],
                "chain": dom["chain"], "type": dom["type"]}
        if max_len is not None and len(seq) > max_len:   # over model's positional cap
            n_skipped_len += 1
            return {"hash": None, "over_len": True, **base}
        return {"hash": chain_hash(model, role, hseq, lseq), **base}

    for cid, blob in domains.items():
        units_out = []
        for unit in blob["units"]:
            h, l = unit.get("heavy"), unit.get("light")
            hseq = h["seq"] if h else None
            lseq = l["seq"] if l else None
            uo = {"heavy": entry("heavy", h, hseq, lseq) if h else None,
                  "light": entry("light", l, hseq, lseq) if l else None}
            units_out.append(uo)
            # only enqueue forward passes for chains we actually embed (hash != None)
            h_ok = uo["heavy"] is not None and uo["heavy"]["hash"] is not None
            l_ok = uo["light"] is not None and uo["light"]["hash"] is not None
            if model in PAIRED_MODELS:
                if h_ok or l_ok:
                    work[f"{model}|{hseq or ''}|{lseq or ''}"] = (hseq if h_ok else None,
                                                                  lseq if l_ok else None)
            else:
                if h_ok:
                    work[f"{model}|H|{hseq}"] = (hseq, None)
                if l_ok:
                    work[f"{model}|L|{lseq}"] = (None, lseq)
        manifest[cid] = {"units": units_out}

    if n_skipped_len:
        print(f"[{model}] skipped {n_skipped_len} chains over max_len={max_len}", flush=True)
    summary = {"model": model, "dim": dim, "n_cids": len(manifest),
               "n_unique_forward": len(work), "paired": model in PAIRED_MODELS,
               "max_len": max_len, "n_skipped_over_len": n_skipped_len}
    (out / "manifest.json").write_text(json.dumps({"summary": summary, "manifest": manifest}))
    print(f"[{model}] {len(manifest)} cids, {len(work)} unique forward passes", flush=True)

    # 2) skip if every output already exists (resumable).
    todo = list(work.items())
    if not overwrite:
        # quick pre-check on the chain hashes referenced by the manifest
        need = False
        for cid, blob in manifest.items():
            for uo in blob["units"]:
                for role in ("heavy", "light"):
                    e = uo[role]
                    if e and e.get("hash") and not (out / f"{e['hash']}.pt").exists():
                        need = True; break
                if need: break
            if need: break
        if not need:
            print(f"[{model}] all tensors present; skipping forward passes", flush=True)
            return

    # 3) load model + run.
    enc = ENCODERS[model](device)
    assert enc.dim == dim
    n_ok = n_skip = n_err = 0
    for ck, (hseq, lseq) in tqdm(todo, desc=model, mininterval=2.0):
        hh = chain_hash(model, "heavy", hseq, lseq) if hseq else None
        lhsh = chain_hash(model, "light", hseq, lseq) if lseq else None
        ph = (out / f"{hh}.pt") if hh else None
        pl = (out / f"{lhsh}.pt") if lhsh else None
        if (not overwrite and (ph is None or ph.exists()) and (pl is None or pl.exists())):
            n_skip += 1
            continue
        try:
            h_emb, l_emb = enc.encode(hseq, lseq)
        except Exception as exc:  # noqa: BLE001
            print(f"[{model}] ERR ctx={ck[:40]} lh={len(hseq) if hseq else 0} "
                  f"ll={len(lseq) if lseq else 0}: {exc}", flush=True)
            n_err += 1
            continue
        for emb, p, exp_len in ((h_emb, ph, len(hseq) if hseq else 0),
                                (l_emb, pl, len(lseq) if lseq else 0)):
            if p is None:
                continue
            assert emb is not None and emb.shape == (exp_len, dim), (
                f"{model}: emb {None if emb is None else tuple(emb.shape)} != ({exp_len},{dim})")
            tmp = p.with_suffix(".pt.tmp")
            torch.save(emb.contiguous(), tmp)
            tmp.replace(p)
        n_ok += 1
    print(f"[{model}] done ok={n_ok} skip={n_skip} err={n_err}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(ALL_MODELS),
                    help="comma list from: " + ",".join(ALL_MODELS))
    ap.add_argument("--domains", default=str(AB_DOMAINS_JSON))
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N cids")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = set(models) - set(ALL_MODELS)
    if bad:
        raise SystemExit(f"unknown models: {sorted(bad)}; choose from {ALL_MODELS}")

    blob = json.loads(Path(args.domains).read_text())
    domains = blob["domains"]
    if args.limit:
        domains = dict(list(domains.items())[:args.limit])
    print(f"[load] {len(domains)} cids with units from {args.domains}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}", flush=True)
    for m in models:
        build_model(m, domains, device, args.overwrite)


if __name__ == "__main__":
    main()
