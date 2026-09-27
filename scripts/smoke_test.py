"""Synthetic software test only, not benchmark data or paper measurements."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import cmap.models.main as M
import cmap.scoring.diagnose_score_components as D

def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    M.device=torch.device('cpu')
    M.args.device='cpu'
    cfg=D.make_config('GECCO',8,32,10)
    model=M.gwnet('synthetic_smoke',cfg,np.eye(10,dtype=np.float32)).cpu()
    x=torch.randn(4,32,10)
    y=torch.randn(4,4,10)
    model.train()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    loss,_=model.compute_batch_loss(x,y)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        prediction=model(x)
        reference=model(model.build_normal_reference(x))
        gap=model.inference_time_frequency_gap(x)
        score=((prediction-reference)**2).sum(2).mean(1)+.3*gap
    assert prediction.shape==(4,4,10),prediction.shape
    assert torch.isfinite(score).all()
    assert 'spot' not in sys.modules
    print('PASS: CPU forward, backward, optimizer step, local score, and SPOT-free imports.')
    print('Synthetic fixture only; no claim of numerical paper reproduction or dataset performance.')

if __name__=='__main__': main()
