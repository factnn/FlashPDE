#!/usr/bin/env python3
"""Verify all 14 FlashPDE operators against eager PyTorch FD in float64."""
import argparse, json, platform
from datetime import datetime, timezone
from pathlib import Path
import torch, triton
from scaling import get_kernel_fns, make_random_fields

ROOT=Path(__file__).resolve().parent
OPERATORS={
 "1d_steady":"burgers_1d_steady", "1d_unsteady":"burgers_1d_unsteady",
 "1d_heat":"diffusion_1d", "2d_compressible":"sod_1d",
 "2d_poisson":"poisson_2d", "2d_transport":"transport_2d",
 "2d_wave":"wave_2d", "2d_allencahn":"allen_cahn",
 "2d_ns_steady":"ldc_2d", "2d_ns_unsteady":"tgv_2d",
 "3d_ns_steady":"ldc_3d", "3d_ns_unsteady":"tgv_3d",
 "3d_poisson":"poisson_3d", "3d_heat":"heat_3d"}
SIZES={
 "burgers_1d_steady":64, "burgers_1d_unsteady":(8,32), "diffusion_1d":(8,32),
 "sod_1d":(8,32), "poisson_2d":16, "transport_2d":(6,12), "wave_2d":(6,12),
 "allen_cahn":(8,32), "ldc_2d":16, "tgv_2d":(6,12), "ldc_3d":8,
 "tgv_3d":(5,8), "poisson_3d":8, "heat_3d":(5,8)}

def fresh(base): return tuple(x.detach().clone().requires_grad_(True) for x in base)
def eval_loss(fn, base, spacing):
    fields=fresh(base); loss=fn(fields,spacing)
    if loss.numel()!=1: loss=loss.square().mean()
    loss.backward(); return loss.detach(),tuple(x.grad.detach() for x in fields)

def verify(op,case,seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    size=SIZES[case]; base=tuple(x.detach() for x in make_random_fields(case,size,"cuda",torch.float64))
    if case=="sod_1d":
        rho=base[0].abs()+1.0; mom=base[1]; energy=mom.square()/(2*rho)+1.0
        base=(rho,mom,energy)
    pt,tr,spacing_fn=get_kernel_fns(case); spacing=spacing_fn(size)
    lp,gp=eval_loss(pt,base,spacing); lt,gt=eval_loss(tr,base,spacing); torch.cuda.synchronize()
    ga=max((a-b).abs().max().item() for a,b in zip(gt,gp)); rn=max(x.abs().max().item() for x in gp)
    tiny=torch.finfo(torch.float64).tiny; la=(lt-lp).abs().item()
    return {"operator":op,"case":case,"grid":list(size) if isinstance(size,tuple) else [size],
      "loss_abs":la,"loss_rel":la/max(lp.abs().item(),tiny),"grad_abs":ga,
      "ref_grad_inf":rn,"grad_rel":ga/max(rn,tiny),"status":"PASS"}

def write_md(path,report):
    m=report["metadata"]; L=["# Gradient Verification Results","",
      "Each FlashPDE operator is compared with its eager PyTorch finite-difference",
      "reference on identical deterministic float64 fields. The check differentiates",
      "the scalar residual loss with respect to every physical input field.","",
      f"- Generated: {m['generated_utc']}",f"- Device: {m['device']}",
      f"- PyTorch: {m['pytorch']}",f"- Triton: {m['triton']}",f"- Seed: {m['seed']}",
      f"- Pass rule: grad_abs <= {m['atol']:.0e} or grad_rel <= {m['rtol']:.0e}","",
      "| Operator | Case | Grid | Loss abs. | Grad abs. | Ref. grad inf. | Grad rel. | Status |",
      "|---|---|---:|---:|---:|---:|---:|:---:|"]
    for r in report["results"]:
      grid="x".join(map(str,r.get("grid",[]))) or "-"
      if r["status"]=="PASS": L.append(f"| `{r['operator']}` | `{r['case']}` | {grid} | {r['loss_abs']:.3e} | {r['grad_abs']:.3e} | {r['ref_grad_inf']:.3e} | {r['grad_rel']:.3e} | PASS |")
      else: L.append(f"| `{r['operator']}` | `{r['case']}` | {grid} | - | - | - | - | **FAIL** |")
    L += ["","Regenerate with:","","```bash","python verify_gradients.py --gpu 0","```","",
      "These checks establish implementation agreement for the same discrete operators;",
      "they do not measure discretization accuracy or trained-solution accuracy."]
    path.write_text("\n".join(L)+"\n")

def metadata(a):
 return {"generated_utc":datetime.now(timezone.utc).isoformat(),"device":torch.cuda.get_device_name(a.gpu),
  "pytorch":torch.__version__,"triton":triton.__version__,"python":platform.python_version(),
  "seed":a.seed,"dtype":"float64","atol":a.atol,"rtol":a.rtol}

def main():
 import subprocess, sys, tempfile
 p=argparse.ArgumentParser(); p.add_argument("--operator",choices=["all",*OPERATORS],default="all")
 p.add_argument("--gpu",type=int,default=0); p.add_argument("--seed",type=int,default=42)
 p.add_argument("--atol",type=float,default=1e-8); p.add_argument("--rtol",type=float,default=1e-7)
 p.add_argument("--output",type=Path,default=ROOT/"verification_results.json")
 p.add_argument("--markdown",type=Path,default=ROOT/"VERIFICATION.md"); a=p.parse_args()
 torch.cuda.set_device(a.gpu)
 if a.operator=="all":
  rows=[]; failed=False
  with tempfile.TemporaryDirectory(prefix="flashpde_verify_") as d:
   for op in OPERATORS:
    out=Path(d)/f"{op}.json"; md=Path(d)/f"{op}.md"
    cmd=[sys.executable,str(Path(__file__).resolve()),"--operator",op,"--gpu",str(a.gpu),
         "--seed",str(a.seed),"--atol",str(a.atol),"--rtol",str(a.rtol),
         "--output",str(out),"--markdown",str(md)]
    proc=subprocess.run(cmd,text=True,capture_output=True)
    if proc.stdout: print(proc.stdout.strip(),flush=True)
    if out.exists(): row=json.loads(out.read_text())["results"][0]
    else: row={"operator":op,"case":OPERATORS[op],"grid":SIZES[OPERATORS[op]],"status":"FAIL","error":proc.stderr.strip() or f"exit {proc.returncode}"}
    if proc.returncode or row["status"]!="PASS": failed=True
    rows.append(row)
  report={"metadata":metadata(a),"results":rows}; a.output.write_text(json.dumps(report,indent=2)+"\n"); write_md(a.markdown,report)
  raise SystemExit(1 if failed else 0)
 op=a.operator; case=OPERATORS[op]; failed=False
 try:
  r=verify(op,case,a.seed)
  if r["grad_abs"]>a.atol and r["grad_rel"]>a.rtol: r["status"]="FAIL"; failed=True
  print(f"{op:18s} loss={r['loss_abs']:.3e} grad={r['grad_abs']:.3e} rel={r['grad_rel']:.3e} {r['status']}",flush=True)
 except BaseException as e:
  failed=True; r={"operator":op,"case":case,"grid":SIZES.get(case,[]),"status":"FAIL","error":repr(e)}
  print(f"{op:18s} ERROR {e}",flush=True)
 report={"metadata":metadata(a),"results":[r]}; a.output.write_text(json.dumps(report,indent=2)+"\n"); write_md(a.markdown,report)
 raise SystemExit(1 if failed else 0)
if __name__=="__main__": main()
