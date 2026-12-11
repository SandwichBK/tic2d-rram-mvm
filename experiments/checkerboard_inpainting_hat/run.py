"""From-scratch paired unaware/HAT training for Olivetti inpainting."""
from pathlib import Path
import sys
import json
import csv
import argparse
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from threadpoolctl import threadpool_limits
from experiments.checkerboard_inpainting.run import MASK, metrics, loss_gradient
from rram_mvm.noise_mapping import map_peak_clipping
from rram_mvm.config import WRITE_SD, READ_SD, G_MAX
from rram_mvm.plotting import apply_publication_style, style_axes, save_figure
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'checkerboard_inpainting'
NL = float(np.hypot(WRITE_SD, READ_SD)/G_MAX)
SEEDS = (101, 202, 303)
STEPS = 3000
METHODS = ('Unaware', 'Unaware + clipping', 'HAT', 'HAT + clipping')
COLORS = ('#888888', '#0072B2', '#D55E00', '#009E73')


def noisy_loss_gradient(weights, images, noise, nl=NL, reg=.001):
    """Reparameterized gradient, including derivative through max(abs(W))."""
    total, gradient = 0., np.zeros_like(weights)
    peaks = np.max(np.abs(weights), axis=(1,2))
    for epsilon in noise:
        mapped = weights + nl * peaks[:,None,None] * epsilon
        loss, grad = loss_gradient(mapped.ravel(), images, 0.)
        grad = grad.reshape(weights.shape)
        chain = np.zeros_like(weights)
        for layer in range(2):
            ties = np.abs(weights[layer]) == peaks[layer]
            peak_grad = ties * np.sign(weights[layer]) / ties.sum()
            chain[layer] = nl * np.sum(grad[layer]*epsilon[layer]) * peak_grad
        total += loss
        gradient += grad + chain
    return (total/len(noise) + reg*np.mean(weights**2),
            gradient/len(noise) + 2*reg*weights/weights.size)


def validation_loss(weights, images, noise, hat):
    peaks=np.max(np.abs(weights),axis=(1,2))
    draws=noise if hat else np.zeros((1,2,32,32))
    losses=[]
    for epsilon in draws:
        w=weights + NL*peaks[:,None,None]*epsilon
        losses.append(np.mean((w[0]@(images*MASK)@w[1]-images)[:,~MASK]**2))
    return float(np.mean(losses))


def train_pair(images, validation, seed, steps=STEPS):
    rng=np.random.default_rng(seed)
    base=np.eye(32)+.25*(np.eye(32,k=1)+np.eye(32,k=-1))
    initial=np.stack((base,base)) + rng.normal(0,.005,(2,32,32))
    val_noise=np.random.default_rng(80808).normal(size=(32,2,32,32))
    models=[]; histories=[]; selections=[]
    for hat in (False,True):
        weights=initial.copy(); first=np.zeros_like(weights); second=first.copy()
        batches=np.random.default_rng(seed+1000)
        noise_rng=np.random.default_rng(seed+2000)
        best=float('inf'); selected=None; best_step=0; history=[]
        for step in range(1,steps+1):
            batch=images[batches.choice(len(images),32,replace=False)]
            if hat:
                # Four noise draws per update, with antithetic pairs.
                eps=noise_rng.normal(size=(2,2,32,32)); eps=np.concatenate((eps,-eps))
                loss,grad=noisy_loss_gradient(weights,batch,eps)
            else:
                loss,grad=loss_gradient(weights.ravel(),batch,.001)
                grad=grad.reshape(weights.shape)
            first=.9*first+.1*grad; second=.999*second+.001*grad**2
            lr=.0001+.5*(.003-.0001)*(1+np.cos(np.pi*(step-1)/steps))
            weights-=lr*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
            if step==1 or step%100==0:
                val=validation_loss(weights,validation,val_noise,hat)
                history.append((step,float(loss),val,lr))
                if val<best: best=val; selected=weights.copy(); best_step=step
        # Balance norms without changing either the clean mapping or noise distribution.
        scale=np.sqrt(np.linalg.norm(selected[1])/np.linalg.norm(selected[0]))
        selected[0]*=scale; selected[1]/=scale
        models.append(selected); histories.append(history)
        selections.append(dict(seed=seed,training='HAT' if hat else 'Unaware',step=best_step,validation_mse=best))
        print(selections[-1],flush=True)
    return np.array(models),np.array(histories),selections,initial


def evaluate(models, images, repeats=200):
    mapped=[]
    for pair in models:
        methods=[]
        for weights in pair:
            clipped=np.array([map_peak_clipping(w,NL)[0] for w in weights])
            methods.extend((weights,clipped))
        mapped.append(methods)
    mapped=np.array(mapped)
    rng=np.random.default_rng(20261211)  # same test stream as previous experiment
    values=np.empty((len(models),repeats,4,len(images),4))
    examples=None
    for trial in range(repeats):
        noise=(rng.normal(0,WRITE_SD,(2,32,32))+rng.normal(0,READ_SD,(2,32,32)))/G_MAX
        for seed,methods in enumerate(mapped):
            for method,weights in enumerate(methods):
                noisy=weights+noise*np.max(np.abs(weights),axis=(1,2))[:,None,None]
                prediction=np.where(MASK,images,noisy[0]@(images*MASK)@noisy[1])
                values[seed,trial,method]=metrics(prediction,images)
                if trial==0 and seed==0:
                    if examples is None: examples=np.empty((4,*images.shape))
                    examples[method]=prediction
    return values,examples,mapped


def bootstrap(values, labels):
    # Crossed paired resampling of training seed, hardware trial, and subject.
    grouped=np.stack([values[:,:,:,labels==p].mean(axis=3) for p in np.unique(labels)],axis=3)
    rng=np.random.default_rng(54321); draws=[]
    for _ in range(3000):
        seeds=rng.integers(0,len(values),len(values)); trials=rng.integers(0,values.shape[1],values.shape[1])
        people=rng.integers(0,6,6)
        draws.append(grouped[seeds][:,trials][:,:,:,people].mean(axis=(0,1,3)))
    draws=np.array(draws)
    comparisons={}
    for name,a,b in [('clipping_on_unaware',1,0),('HAT_vs_unaware',2,0),
                      ('clipping_on_HAT',3,2),('combined_vs_unaware',3,0)]:
        comparisons[name]=dict(mean=(values[:,:,a]-values[:,:,b]).mean(axis=(0,1,2)).tolist(),
                              ci95=np.quantile(draws[:,a]-draws[:,b],[.025,.975],axis=0).tolist())
    return np.quantile(draws,[.025,.975],axis=0),comparisons


def plot(images, labels, ids, examples, values, mapped, summary, histories):
    apply_publication_style()
    fig=plt.figure(figsize=(14,10))
    grid=fig.add_gridspec(2,1,height_ratios=(1.6,1),left=.065,right=.97,top=.90,bottom=.13,hspace=.32)
    top=grid[0].subgridspec(3,6,wspace=.12,hspace=.16)
    picks=[np.flatnonzero(labels==p)[0] for p in np.unique(labels)[:3]]
    titles=['Reference','50% observed',*METHODS]
    for row,pick in enumerate(picks):
        panels=[images[pick],np.where(MASK,images[pick],.5),*examples[:,pick]]
        for col,panel in enumerate(panels):
            ax=fig.add_subplot(top[row,col]); ax.imshow(panel,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            if row==0: ax.set_title(titles[col],fontsize=10)
            if col==0: ax.set_ylabel(f'Subject {labels[pick]}\nimage {ids[pick]}',fontsize=9)
    bottom=grid[1].subgridspec(1,3,wspace=.32)
    means=np.array(summary['mean_metrics']); ci=np.array(summary['ci95'])
    for panel,(metric,title) in enumerate(((1,'PSNR (dB)'),(2,'SNDR (dB)'),(3,'Correlation'))):
        ax=fig.add_subplot(bottom[panel])
        for seed in range(len(values)):
            points=values[seed,:,:,:,metric].mean(axis=(0,2))
            ax.plot(range(4),points,'o-',color='#BBBBBB',alpha=.65,lw=.8,markersize=3)
        for i in range(4):
            ax.errorbar(i,means[i,metric],yerr=[[means[i,metric]-ci[0,i,metric]],[ci[1,i,metric]-means[i,metric]]],
                        fmt='o',color=COLORS[i],markersize=7,capsize=4)
            ax.text(i,ci[1,i,metric]+(.018 if metric==3 else .6),f'{means[i,metric]:.3f}' if metric==3 else f'{means[i,metric]:.2f}',ha='center',fontsize=9)
        ax.set_xticks(range(4),['Unaware','Unaware\n+ clip','HAT','HAT\n+ clip'])
        ax.set_xlim(-.45,3.45);ax.set_ylim(0,1 if metric==3 else ci[1,:,metric].max()*1.2)
        ax.set_ylabel(title);ax.set_title(f'{"ABC"[panel]}   {title}',loc='left');style_axes(ax)
    fig.suptitle('From-scratch hardware-aware training for face completion',fontsize=16,fontweight='bold',y=.975)
    fig.text(.5,.935,'Same initialization, optimizer and update budget per pair; two 32 × 32 matrix products',ha='center')
    fig.text(.5,.065,'3 paired training seeds; 60 test photos / 6 unseen people; 200 paired hardware realizations; missing pixels only.',ha='center',fontsize=9)
    fig.text(.5,.038,'Dots: grand means; whiskers: 95% crossed bootstrap CI; gray lines: training-seed means. Images: first seed, first hardware trial.\nFixed examples and display range [0, 1]; no output clamping in metrics. Peak Clipping is applied after training.',ha='center',fontsize=8,color='#555555')
    save_figure(fig,HERE/'figures'/'hat_comparison')
    errors=np.abs(examples[:,picks]-images[picks])*~MASK
    fig,axes=plt.subplots(3,4,figsize=(10,7.5))
    fig.subplots_adjust(left=.08,right=.88,top=.90,bottom=.10,hspace=.15,wspace=.10)
    for row,pick in enumerate(picks):
        for method in range(4):
            ax=axes[row,method]
            im=ax.imshow(errors[method,row],cmap='magma',vmin=0,vmax=errors.max(),interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title(METHODS[method],fontsize=10)
            if method==0:ax.set_ylabel(f'Subject {labels[pick]}',fontsize=9)
    cax=fig.add_axes((.91,.28,.015,.38));fig.colorbar(im,cax=cax).set_label('Absolute missing-pixel error')
    fig.suptitle('Paired reconstruction errors',fontsize=15,fontweight='bold')
    fig.text(.5,.04,'Same examples as main figure; seed 101, hardware trial 1; one shared linear color scale. Known-pixel error is zero.',ha='center',fontsize=8)
    save_figure(fig,HERE/'figures'/'hat_error_maps')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5));fig.subplots_adjust(left=.07,right=.97,bottom=.23,top=.84,wspace=.32)
    for layer in range(2):
        ax=axes[layer]
        for method in (0,2):
            for seed in range(3):
                w=mapped[seed,method,layer]
                ax.plot(np.arange(1,1025),np.sort(np.abs(w).ravel())[::-1],color=COLORS[method],alpha=.65,label=METHODS[method] if seed==0 else None)
        ax.set_xscale('log');ax.set_ylim(bottom=0);ax.set_xlabel('Weight rank (log scale)');ax.set_ylabel('Absolute weight')
        ax.set_title(f'Layer {"AB"[layer]}: learned weights');ax.legend(frameon=False);style_axes(ax)
    for mode in range(2):
        for seed in range(3):
            history=histories[seed,mode]
            axes[2].plot(history[:,0],history[:,2],color=COLORS[2*mode],alpha=.65,label=('HAT: noisy validation' if mode else 'Unaware: clean validation') if seed==0 else None)
    axes[2].set_yscale('log');axes[2].set_xlabel('Training updates');axes[2].set_ylabel('Validation MSE (log scale)')
    axes[2].set_title('Checkpoint-selection objectives');axes[2].legend(frameon=False,fontsize=8);style_axes(axes[2])
    fig.text(.5,.06,'Three runs per training method. Validation curves use different objectives and are not an apples-to-apples quality comparison.',ha='center',fontsize=8)
    save_figure(fig,HERE/'figures'/'hat_diagnostics')


def main(retrain=False):
    data=HERE/'data';data.mkdir(parents=True,exist_ok=True)
    faces=fetch_olivetti_faces(data_home=str(OLD/'data'/'cache'))
    images=faces.images.reshape(400,32,2,32,2).mean(axis=(2,4)).astype(float)
    splits=json.loads((OLD/'data'/'split.json').read_text())
    (data/'split.json').write_text(json.dumps(splits,indent=2))
    indices={k:np.flatnonzero(np.isin(faces.target,v)) for k,v in splits.items()}
    if (data/'models.npz').exists() and not retrain:
        saved=np.load(data/'models.npz'); models=saved['models'];histories=saved['histories']
    else:
        models=[];histories=[];selections=[];initials=[]
        for seed in SEEDS:
            pair,history,selection,initial=train_pair(images[indices['train']],images[indices['validation']],seed)
            models.append(pair);histories.append(history);selections.extend(selection);initials.append(initial)
        models=np.array(models);histories=np.array(histories)
        np.savez_compressed(data/'models.npz',models=models,histories=histories,initials=initials)
        (data/'training.json').write_text(json.dumps(dict(seeds=SEEDS,steps=STEPS,batch_size=32,regularization=.001,
            optimizer='Adam',learning_rate='cosine 0.003 to 0.0001',hat_noise_draws=4,validation_noise_draws=32,selections=selections),indent=2))
    ids=indices['test'];test=images[ids];labels=faces.target[ids]
    values,examples,mapped=evaluate(models,test)
    ci,comparisons=bootstrap(values,labels)
    summary=dict(methods=METHODS,metric_order=['MSE','PSNR','SNDR','correlation'],nl=NL,
                 mean_metrics=values.mean(axis=(0,1,3)).tolist(),ci95=ci.tolist(),comparisons=comparisons,
                 seed_mean_metrics=values.mean(axis=(1,3)).tolist(),
                 clean_psnr=[[float(metrics(w[0]@(test*MASK)@w[1],test)[:,1].mean()) for w in seed] for seed in mapped],
                 layers=[dict(seed=SEEDS[s],method=METHODS[m],layer='AB'[l],peak=float(np.max(np.abs(w))),
                             rpr=float(np.sqrt(np.mean(w*w))/np.max(np.abs(w))))
                         for s,seed in enumerate(mapped) for m,weights in enumerate(seed) for l,w in enumerate(weights)])
    (data/'summary.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(data/'results.npz',metrics=values,examples=examples,mapped=mapped,images=test,labels=labels,image_ids=ids)
    with (data/'per_image.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow(['seed','method','image_id','subject','mean_MSE','mean_PSNR','mean_SNDR','mean_correlation'])
        for seed in range(3):
            for method in range(4):
                for i,index in enumerate(ids):writer.writerow([SEEDS[seed],METHODS[method],index,labels[i],*values[seed,:,method,i].mean(axis=0)])
    plot(test,labels,ids,examples,values,mapped,summary,histories)
    print(json.dumps(dict(mean_metrics=summary['mean_metrics'],comparisons=comparisons),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--retrain',action='store_true');args=parser.parse_args()
    with threadpool_limits(limits=1):main(args.retrain)
