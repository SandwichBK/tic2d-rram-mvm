"""Numerical and experiment-integrity checks; run after run.py."""
import json
import numpy as np
from run import loss_gradient, MASK, HERE, metrics

rng = np.random.default_rng(123)
images = rng.uniform(0,1,(3,32,32))
theta = rng.normal(0,.2,2048)
direction = rng.normal(size=2048); direction /= np.linalg.norm(direction)
value, grad = loss_gradient(theta,images,.01)
eps=1e-5
numerical=(loss_gradient(theta+eps*direction,images,.01)[0]-
           loss_gradient(theta-eps*direction,images,.01)[0])/(2*eps)
np.testing.assert_allclose(numerical,grad@direction,rtol=1e-6,atol=1e-8)
split=json.loads((HERE/'data/split.json').read_text())
assert len(set(sum(split.values(),[]))) == 40
assert [len(split[k]) for k in ('train','validation','test')] == [28,6,6]
data=np.load(HERE/'data/results.npz')
assert data['metrics'].shape == (200,2,60,4)
assert np.isfinite(data['metrics']).all()
for method in range(2):
    np.testing.assert_array_equal(data['examples'][method][:,MASK],data['images'][:,MASK])
    np.testing.assert_allclose(metrics(data['examples'][method],data['images']),data['metrics'][0,method])
assert (~MASK).sum() == 512
# PSNR - SNDR is determined solely by reference signal power.
delta=data['metrics'][:,:,:,1]-data['metrics'][:,:,:,2]
expected=-10*np.log10(np.mean(data['images'][:,~MASK]**2,axis=1))
np.testing.assert_allclose(delta,np.broadcast_to(expected,delta.shape),atol=1e-12)
for key in ('a','b'):
    assert np.max(np.abs(data['clipped_'+key])) <= np.max(np.abs(data[key]))
print('PASS: analytic gradient, disjoint split, metric recomputation, observed pixels, shapes and thresholds.')
