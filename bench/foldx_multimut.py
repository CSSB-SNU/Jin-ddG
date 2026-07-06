#!/usr/bin/env python3
"""FoldX binding-ΔΔG for the SHARED double/triple multi-mutation candidate list, run on bio-ai.

STDLIB ONLY (no gemmi / numpy / pandas): the renumbered repaired PDB (renum.pdb), the (chain,
label_seq, icode)->renum idmap, and the cached WT binding dG + chain groups are precomputed on
cssb-master (data_prep/foldx_prep_renum.py) and staged under --stage. For each combo we write ONE
comma-joined individual_list line -> BuildModel on renum.pdb -> AnalyseComplex on the mutant ->
ddg = mt_interaction - wt_interaction (the SAME binding-ΔΔG convention as the FoldX training labels;
RepairPDB and WT AnalyseComplex are both skipped by reusing the staged bundle).

Sharded (--cid-shard i/N) + multiprocessing over combo chunks. Resumable: combo_ids already in the
output CSV are skipped, so a killed/timed-out task resumes on resubmission.

  python bench/foldx_multimut.py --candidates .../multimut_candidates.jsonl \
    --stage .../foldx_stage --foldx-dir /tmp/foldx --out .../foldx_multi.s0.csv \
    --cid-shard 0/9 --procs 112
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"          # fixed mutation axis (matches config.AA_ORDER)
FOLDX_GLOBAL = ["--water=-IGNORE", "--pH=7"]  # same global flags as the label pipeline
BUILD_TIMEOUT = 60 * 60 * 12
ANALYSE_TIMEOUT = 60 * 30

CFG: dict = {}                              # {stage, foldx_dir, foldx_bin, scratch} — set per process


def _foldx(args, cwd, timeout):
    return subprocess.run([CFG["foldx_bin"]] + args + FOLDX_GLOBAL, cwd=str(cwd),
                          timeout=timeout, capture_output=True, text=True)


def _link_molecules(workdir: Path):
    mol = Path(CFG["foldx_dir"]) / "molecules"
    if mol.exists() and not (workdir / "molecules").exists():
        os.symlink(mol, workdir / "molecules")
    rot = Path(CFG["foldx_dir"]) / "rotabase.txt"
    if rot.exists() and not (workdir / "rotabase.txt").exists():
        os.symlink(rot, workdir / "rotabase.txt")


def _interaction_energy(summary: Path):
    if not summary.exists():
        return None
    lines = summary.read_text().splitlines()
    for i, ln in enumerate(lines):
        cells = ln.split("\t")
        if "Interaction Energy" in cells:
            col = cells.index("Interaction Energy")
            for dl in lines[i + 1:]:
                dc = dl.split("\t")
                if len(dc) > col and dc[0].strip():
                    try:
                        return float(dc[col])
                    except ValueError:
                        continue
            break
    return None


def _analyse(workdir: Path, pdb_name: str, groups: str):
    base = pdb_name[:-4] if pdb_name.endswith(".pdb") else pdb_name
    summary = workdir / f"Summary_{base}_AC.fxout"
    if not summary.exists():
        _foldx(["--command=AnalyseComplex", f"--pdb={pdb_name}", "--pdb-dir=.", "--output-dir=.",
                f"--analyseComplexChains={groups}"], workdir, ANALYSE_TIMEOUT)
        if not summary.exists():
            return None
    return _interaction_energy(summary)


def run_chunk(arg):
    """BuildModel one chunk of a complex's combos on the staged renum.pdb; return per-combo ddG."""
    cid, combos = arg
    sd = Path(CFG["stage"]) / cid
    renum_src, idf, wtf = sd / "renum.pdb", sd / "idmap.json", sd / "wt_bind.json"
    if not (renum_src.exists() and idf.exists() and wtf.exists()):
        return [(cid, c["combo_id"], c["n_mut"], None) for c in combos], 0.0
    wt = json.loads(wtf.read_text())
    wt_dg, groups = wt["wt_bind_dG"], wt["groups"]
    idmap = {tuple(k.split("|")): v for k, v in json.loads(idf.read_text()).items()}
    scratch = Path(tempfile.mkdtemp(prefix=f"fxmm_{cid}_", dir=CFG["scratch"]))
    t0 = time.time()
    try:
        _link_molecules(scratch)
        renum = scratch / "renum.pdb"
        renum.write_text(renum_src.read_text())
        base = "renum"
        lines, meta = [], []               # meta: (combo_id, n_mut, 1-based line idx or None)
        for c in combos:
            parts, ok = [], True
            for m in c["muts"]:
                nn = (idmap.get((m["chain"], str(m["label_seq"]), ""))
                      or idmap.get((m["chain"], str(m["label_seq"]), " ")))
                if nn is None:
                    ok = False
                    break
                parts.append(f'{AA_ORDER[int(m["wt_idx"])]}{m["chain"]}{nn}{m["mt_aa"]}')
            if ok and parts:
                lines.append(",".join(parts) + ";")
                meta.append((c["combo_id"], c["n_mut"], len(lines)))
            else:
                meta.append((c["combo_id"], c["n_mut"], None))
        if lines:
            (scratch / "individual_list.txt").write_text("\n".join(lines) + "\n")
            _foldx(["--command=BuildModel", f"--pdb={renum.name}", "--pdb-dir=.", "--output-dir=.",
                    "--mutant-file=individual_list.txt", "--numberOfRuns=1"], scratch, BUILD_TIMEOUT)
        res = []
        for combo_id, n_mut, idx in meta:
            ddg = None
            if idx is not None:
                mp = scratch / f"{base}_{idx}.pdb"
                if mp.exists():
                    mt_dg = _analyse(scratch, mp.name, groups)
                    ddg = (mt_dg - wt_dg) if mt_dg is not None else None
            res.append((cid, combo_id, n_mut, ddg))
        return res, time.time() - t0
    except Exception:
        return [(cid, c["combo_id"], c["n_mut"], None) for c in combos], time.time() - t0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _init(cfg):
    CFG.update(cfg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--stage", required=True, help="dir with <cid>/{renum.pdb,idmap.json,wt_bind.json}")
    ap.add_argument("--foldx-dir", required=True, help="dir with the foldx binary + molecules/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default="/tmp")
    ap.add_argument("--cid-shard", default=None, help="'i/N' round-robin cid shard")
    ap.add_argument("--procs", type=int, default=112)
    ap.add_argument("--chunk", type=int, default=25)
    a = ap.parse_args()
    cfg = {"stage": a.stage, "foldx_dir": a.foldx_dir,
           "foldx_bin": str(Path(a.foldx_dir) / "foldx"), "scratch": a.scratch}

    cand = {}
    with open(a.candidates) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rec = json.loads(ln)
                cand[str(rec["cid"])] = rec["combos"]
    cids = sorted(cand.keys())
    if a.cid_shard:
        si, sn = (int(x) for x in a.cid_shard.split("/"))
        cids = cids[si::sn]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and out.stat().st_size > 0:
        with open(out) as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) >= 2:
                    done.add(row[1])           # combo_id
        print(f"[foldx-mm] resume: {len(done)} combos already in {out}", flush=True)

    chunks = []
    for cid in cids:
        todo = [c for c in cand[cid] if c["combo_id"] not in done]
        for i in range(0, len(todo), a.chunk):
            chunks.append((cid, todo[i:i + a.chunk]))
    n_combo = sum(len(ch[1]) for ch in chunks)
    print(f"[foldx-mm] shard {a.cid_shard}: {len(cids)} cids, {n_combo} undone combos, "
          f"{len(chunks)} chunks, procs={a.procs}", flush=True)

    fh = open(out, "a", newline="")
    w = csv.writer(fh)
    if out.stat().st_size == 0:
        w.writerow(["cid", "combo_id", "n_mut", "ddg"]); fh.flush()

    cpu_s = 0.0
    n_written = n_scored = 0
    _t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(cfg,)) as pool:
        for res, dt in pool.imap_unordered(run_chunk, chunks, chunksize=1):
            cpu_s += dt
            for cid, cbid, nm, ddg in res:
                w.writerow([cid, cbid, nm, ("" if ddg is None else f"{ddg:.4f}")])
                n_written += 1
                n_scored += (ddg is not None)
            fh.flush()
    fh.close()
    print(f"[foldx-mm] wrote {n_written} rows ({n_scored} scored, {n_written - n_scored} NaN) in "
          f"{time.time() - _t0:.0f}s wall; FoldX CPU {cpu_s:.0f} core-s "
          f"= {cpu_s * 1000 / max(n_scored, 1):.0f} ms/combo (single-core)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
