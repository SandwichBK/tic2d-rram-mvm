"""Check noise-aware gradients and paired experiment integrity."""
import json
import numpy as np
from run import noisy_loss_gradient, NL, HERE, OLD, MASK, metrics, loss_gradient, evaluate

rng=np.random.default_rng(74)
w=rng.normal(0,.2,(2,32,32)); images=rng.uniform(0,1,(3,32,32))
noise=rng.normal(size=(4,2,32,32)); direction=rng.normal(size=w.shape)
direction/=np.linalg.norm(direction)
loss,gradient=noisy_loss_gradient(w,images,noise)
step=1e-5
numerical=(noisy_loss_gradient(w+step*direction,images,noise)[0]-
           noisy_loss_gradient(w-step*direction,images,noise)[0])/(2*step)
np.testing.assert_allclose(numerical,np.sum(gradient*direction),rtol=1e-5,atol=1e-8)
plain_loss,plain_grad=loss_gradient(w.ravel(),images,.001)
zero_loss,zero_grad=noisy_loss_gradient(w,images,noise,nl=0)
np.testing.assert_allclose(zero_loss,plain_loss)
np.testing.assert_allclose(zero_grad.ravel(),plain_grad,atol=1e-12)
print('PASS: noise reparameterization gradient including peak derivative; zero-noise equivalence.')

if (HERE/'data/results.npz').exists():
    data=np.load(HERE/'data/results.npz');models=np.load(HERE/'data/models.npz')
    assert data['metrics'].shape==(3,200,4,60,4)
    assert np.isfinite(data['metrics']).all()
    assert json.loads((HERE/'data/split.json').read_text())==json.loads((OLD/'data/split.json').read_text())
    for m in range(4):
        np.testing.assert_array_equal(data['examples'][m][:,MASK],data['images'][:,MASK])
        np.testing.assert_allclose(metrics(data['examples'][m],data['images']),data['metrics'][0,0,m])
    repeated,examples,mapped=evaluate(models['models'],data['images'],repeats=1)
    np.testing.assert_allclose(repeated[:,0],data['metrics'][:,0])
    np.testing.assert_allclose(examples,data['examples'])
    assert models['initials'].shape==(3,2,32,32)
    for seed in range(3):
        assert not np.array_equal(models['models'][seed,0],models['models'][seed,1])
    print('PASS: split reuse, finite results, observed pixels, metric recomputation, paired replay, fresh initializations.')
