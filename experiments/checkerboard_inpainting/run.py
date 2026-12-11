"""Olivetti checkerboard completion with two 32x32 analog matrix products."""
from pathlib import Path
import sys
import json
import csv
import argparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import fetch_olivetti_faces
from threadpoolctl import threadpool_limits
from rram_mvm.config import WRITE_SD, READ_SD, G_MAX
from rram_mvm.noise_mapping import map_peak_clipping
from rram_mvm.plotting import apply_publication_style, save_figure, style_axes
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SEED = 42
SIZE = 32
MASK = (np.indices((SIZE, SIZE)).sum(axis=0) % 2 == 0)


def loss_gradient(theta, images, regularization):
    a, b = theta.reshape(2, SIZE, SIZE)
    z = images * MASK
    az = a @ z
    residual = (az @ b - images) * ~MASK
    scale = images.shape[0] * (~MASK).sum()
    value = np.sum(residual**2) / scale
    grad_a = np.sum((residual @ b.T) @ z.transpose(0, 2, 1), axis=0) * (2 / scale)
    grad_b = np.sum(az.transpose(0, 2, 1) @ residual, axis=0) * (2 / scale)
    value += regularization * np.mean(theta**2)
    gradient = np.stack((grad_a, grad_b)).ravel() + 2 * regularization * theta / theta.size
    return value, gradient


def fit(train, validation):
    # Deterministic, local interpolation initialization; never fitted on test faces.
    initial = np.eye(SIZE) + 0.25 * (np.eye(SIZE, k=1) + np.eye(SIZE, k=-1))
    theta = np.stack((initial, initial)).ravel()
    candidates = []
    for reg in (0.001, 0.01, 0.1):
        result = minimize(loss_gradient, theta, args=(train, reg), jac=True,
                          method="L-BFGS-B", options={"maxiter":400, "ftol":1e-10})
        a, b = result.x.reshape(2, SIZE, SIZE)
        # Resolve the reciprocal scaling ambiguity without changing A Z B.
        scale = np.sqrt(np.linalg.norm(b) / np.linalg.norm(a))
        a, b = a * scale, b / scale
        mse = np.mean(((a @ (validation * MASK) @ b - validation)[:, ~MASK])**2)
        record = dict(regularization=reg, validation_mse=float(mse),
                      iterations=int(result.nit), converged=bool(result.success),
                      message=str(result.message))
        print(record, flush=True)
        candidates.append((mse, a.copy(), b.copy(), record))
    best = min(candidates, key=lambda item: item[0])
    return best[1], best[2], [c[3] for c in candidates], best[3]["regularization"]


def metrics(prediction, truth):
    p, y = prediction[:, ~MASK], truth[:, ~MASK]
    mse = np.mean((p-y)**2, axis=1)
    psnr = -10 * np.log10(mse)  # fixed data range 1, no output clipping
    sndr = 10 * np.log10(np.mean(y*y, axis=1) / mse)
    pc, yc = p-p.mean(axis=1, keepdims=True), y-y.mean(axis=1, keepdims=True)
    corr = np.sum(pc*yc, axis=1) / np.sqrt(np.sum(pc*pc, axis=1)*np.sum(yc*yc, axis=1))
    return np.stack((mse, psnr, sndr, corr), axis=-1)


def evaluate(images, a, b, repeats=200):
    nl = float(np.hypot(WRITE_SD, READ_SD) / G_MAX)
    ca, ta = map_peak_clipping(a, nl)
    cb, tb = map_peak_clipping(b, nl)
    rng = np.random.default_rng(20261211)
    results = np.empty((repeats, 2, len(images), 4))
    examples = None
    for trial in range(repeats):
        # Fixed device realization across all faces within a trial; independent layers.
        noise = (rng.normal(0, WRITE_SD, (2, SIZE, SIZE)) +
                 rng.normal(0, READ_SD, (2, SIZE, SIZE))) / G_MAX
        predictions = []
        for method, (wa, wb) in enumerate(((a, b), (ca, cb))):
            noisy_a = wa + noise[0] * np.max(np.abs(wa))
            noisy_b = wb + noise[1] * np.max(np.abs(wb))
            prediction = noisy_a @ (images * MASK) @ noisy_b
            prediction = np.where(MASK, images, prediction)
            assert np.array_equal(prediction[:, MASK], images[:, MASK])
            results[trial, method] = metrics(prediction, images)
            predictions.append(prediction)
        if trial == 0:
            examples = np.stack(predictions)
    return results, examples, (ca, cb), (ta, tb), nl


def bootstrap(results, labels):
    # Crossed resampling: people and shared hardware realizations, paired methods.
    people = np.unique(labels)
    grouped = np.stack([results[:, :, labels == p, 1].mean(axis=2) for p in people], axis=2)
    rng = np.random.default_rng(12345)
    draws = np.empty((5000, 2))
    for i in range(len(draws)):
        subjects = rng.integers(0, len(people), len(people))
        trials = rng.integers(0, len(results), len(results))
        draws[i] = grouped[trials][:, :, subjects].mean(axis=(0, 2))
    return np.quantile(draws, (.025, .975), axis=0), np.quantile(draws[:, 1]-draws[:, 0], (.025, .975))


def plot(images, labels, ids, examples, results, a, b, clipped, summary):
    apply_publication_style()
    fig = plt.figure(figsize=(14, 10))
    outer = fig.add_gridspec(2, 1, height_ratios=(1.65, 1), left=.06, right=.93,
                             top=.90, bottom=.12, hspace=.35)
    top = outer[0].subgridspec(3, 6, wspace=.13, hspace=.17)
    # First image from first three test subjects, chosen by ID before looking at results.
    picks = [np.flatnonzero(labels == p)[0] for p in np.unique(labels)[:3]]
    errors = np.abs(examples[:, picks] - images[picks]) * ~MASK
    vmax = float(errors.max())
    titles = ("Reference", "50% observed", "Unoptimized", "Peak Clipping", "Error: unoptimized", "Error: clipped")
    for row, pick in enumerate(picks):
        panels = (images[pick], np.where(MASK, images[pick], .5), examples[0,pick],
                  examples[1,pick], errors[0,row], errors[1,row])
        for col, panel in enumerate(panels):
            ax = fig.add_subplot(top[row,col])
            im = ax.imshow(panel, cmap="gray" if col<4 else "magma", vmin=0,
                           vmax=1 if col<4 else vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0: ax.set_title(titles[col], fontsize=10)
            if col == 0: ax.set_ylabel(f"Subject {labels[pick]}\nimage {ids[pick]}", fontsize=9)
    cax = fig.add_axes((.945, .555, .009, .19))
    fig.colorbar(im, cax=cax).set_label("Absolute error", fontsize=8)
    bottom = outer[1].subgridspec(1, 3, wspace=.35)
    colors = ("#888888", "#0072B2")
    ax = fig.add_subplot(bottom[0])
    for index, (matrix, clipped_matrix) in enumerate(zip((a,b), clipped)):
        values = np.sort(np.abs(matrix).ravel())[::-1]
        ax.plot(np.arange(1,1025), values, color=colors[index], label=f"Layer {'AB'[index]}")
        ax.axhline(np.max(np.abs(clipped_matrix)), color=colors[index], linestyle="--", lw=1)
    ax.set_xscale("log"); ax.set_ylim(bottom=0)
    ax.set_xlabel("Weight rank (log scale)"); ax.set_ylabel("Absolute weight")
    ax.set_title("A   Weight peaks and thresholds", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8); style_axes(ax)
    ax = fig.add_subplot(bottom[1])
    means = results[:,:,:,1].mean(axis=0)
    for subject in np.unique(labels):
        pair = means[:,labels==subject].mean(axis=1)
        ax.plot((0,1),pair,"o-",color="#AAAAAA",lw=1,markersize=4,alpha=.8)
    overall = means.mean(axis=1)
    ci = np.array(summary["psnr_ci95"])
    for i in range(2):
        ax.errorbar(i,overall[i],yerr=[[overall[i]-ci[0,i]],[ci[1,i]-overall[i]]],
                    fmt="o",color=colors[i],capsize=5,markersize=8,zorder=4)
    ax.set_xticks((0,1),("Unoptimized","Peak Clipping")); ax.set_xlim(-.4,1.4)
    ax.set_ylim(0,max(ci[1])*1.17); ax.set_ylabel("Missing-pixel PSNR (dB)")
    ax.set_title("B   Test subjects (mean + 95% CI)",loc="left",fontsize=11)
    style_axes(ax)
    ax = fig.add_subplot(bottom[2])
    gain = means[1]-means[0]
    counts, _, _ = ax.hist(gain,bins=12,color=colors[1],edgecolor="white")
    ax.set_ylim(0, max(counts)*1.35)
    ax.axvline(0,color="#555555",linestyle="--")
    ax.set_xlabel("PSNR gain per test image (dB)"); ax.set_ylabel("Number of images")
    ax.set_title("C   All 60 held-out test images",loc="left",fontsize=11)
    ax.text(.97,.95,f"Mean gain: {gain.mean():+.2f} dB\n95% CI [{summary['gain_ci95'][0]:.2f}, {summary['gain_ci95'][1]:.2f}]",
            transform=ax.transAxes,ha="right",va="top",fontsize=9)
    style_axes(ax)
    fig.suptitle("Olivetti face completion: unoptimized vs. Peak Clipping",fontsize=17,fontweight="bold",y=.97)
    fig.text(.5,.935,"32 × 32 images  |  Two 32 × 32 matrix products  |  Identity-disjoint train / validation / test",ha="center",fontsize=10)
    fig.text(.5,.065,f"60 test faces / 6 unseen subjects; 200 paired hardware realizations; NL = {summary['nl']:.4f}. Metrics use missing pixels only.",ha="center",fontsize=9)
    fig.text(.5,.04,"Images: first image of first three test subjects, hardware trial 1. Shared display scales; no clipping before metrics.\nCI: paired bootstrap over subjects and hardware trials. Dashed lines in A: analytical clipping thresholds.",ha="center",fontsize=8,color="#555555")
    save_figure(fig,HERE/"figures"/"olivetti_peak_clipping")


def main(retrain=False):
    data_dir = HERE/"data"
    data_dir.mkdir(parents=True,exist_ok=True)
    faces = fetch_olivetti_faces(data_home=str(data_dir/"cache"))
    images = faces.images.reshape(400,32,2,32,2).mean(axis=(2,4)).astype(float)
    people = np.random.default_rng(SEED).permutation(40)
    splits = dict(train=people[:28].tolist(), validation=people[28:34].tolist(), test=people[34:].tolist())
    (data_dir/"split.json").write_text(json.dumps(splits,indent=2),encoding="utf-8")
    indices = {name: np.flatnonzero(np.isin(faces.target, ids)) for name,ids in splits.items()}
    assert not (set(splits['train']) & set(splits['test']))
    model_path = data_dir/"model.npz"
    if model_path.exists() and not retrain:
        model = np.load(model_path); a,b = model['a'],model['b']
    else:
        a,b,candidates,selected = fit(images[indices['train']], images[indices['validation']])
        np.savez(model_path,a=a,b=b)
        (data_dir/"training.json").write_text(json.dumps(dict(candidates=candidates,selected_regularization=selected),indent=2))
    ids = indices['test']; test,labels = images[ids],faces.target[ids]
    results,examples,clipped,thresholds,nl = evaluate(test,a,b)
    ci,gain_ci = bootstrap(results,labels)
    summary = dict(nl=nl,psnr_ci95=ci.tolist(),gain_ci95=gain_ci.tolist(),
                   mean_metrics=results.mean(axis=(0,2)).tolist(),metric_order=['MSE','PSNR','SNDR','correlation'],
                   method_order=['unoptimized','peak_clipping'],thresholds=list(thresholds),
                   noise_free_test_psnr=float(metrics(a@(test*MASK)@b,test)[:,1].mean()),
                   improved_images=int(np.sum((results[:,1,:,1]-results[:,0,:,1]).mean(axis=0)>0)),
                   layers=[dict(peak=float(np.abs(w).max()),rms=float(np.sqrt(np.mean(w*w))),
                                clipped_count=int(np.sum(np.abs(w)>t)),threshold=t)
                           for w,t in zip((a,b),thresholds)])
    (data_dir/"summary.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(data_dir/"results.npz",metrics=results,examples=examples,images=test,
                        labels=labels,image_ids=ids,a=a,b=b,clipped_a=clipped[0],clipped_b=clipped[1])
    with (data_dir/"trials.csv").open('w',newline='') as file:
        writer=csv.writer(file); writer.writerow(['trial','method','image_id','subject','MSE','PSNR','SNDR','correlation'])
        for t in range(len(results)):
            for m,name in enumerate(summary['method_order']):
                for i,index in enumerate(ids): writer.writerow([t+1,name,index,labels[i],*results[t,m,i]])
    plot(test,labels,ids,examples,results,a,b,clipped,summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--retrain',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1): main(args.retrain)
