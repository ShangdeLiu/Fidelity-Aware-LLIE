"""Reconstruct EC601 Experiment 03 summaries from the six supplied outputs.

Usage: python analyze_experiment03.py --inputs /path/to/files --output /path/to/results
Inputs: the results/experiment03_full directory, containing by_image.csv,
        clipping_diagnostics.csv, manifest.json, summary.csv, paired_model_differences.csv,
        and quality_by_image.csv. The original uploaded ZIP layout is also supported.
Requires numpy, matplotlib. Never edits the supplied experiment outputs.
"""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save(path, records):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def bootstrap_ci(values,key):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    samples=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
    return np.quantile(samples,[.025,.975])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();src=args.inputs;out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if (src/'experiment03_final_check.zip').is_file():
        with zipfile.ZipFile(src/'experiment03_final_check.zip') as z:
            def member(name):
                matches=[n for n in z.namelist() if Path(n).name==name]
                assert len(matches)==1,(name,matches)
                return z.read(matches[0]).decode('utf-8')
            b=list(csv.DictReader(io.StringIO(member('by_image.csv'))))
            d=list(csv.DictReader(io.StringIO(member('clipping_diagnostics.csv'))))
            manifest=json.loads(member('manifest.json'))
        input_names=['experiment03_final_check.zip','summary(1).csv',
                     'paired_model_differences.csv','quality_by_image.csv']
        summary_name='summary(1).csv'
    else:
        b=rows(src/'by_image.csv');d=rows(src/'clipping_diagnostics.csv')
        manifest=json.loads((src/'manifest.json').read_text())
        summary_name='summary.csv'
        input_names=['by_image.csv','clipping_diagnostics.csv','manifest.json',
                     'summary.csv','paired_model_differences.csv','quality_by_image.csv']
    s=rows(src/summary_name);q=rows(src/'quality_by_image.csv')
    paired=rows(src/'paired_model_differences.csv')
    names=sorted({r['image'] for r in q})
    assert len(names)==15 and len(q)==30 and len(b)==540 and len(d)==270
    assert len(s)==108 and len(paired)==18
    assert len({(r['image'],r['model']) for r in q})==30
    assert all(int(r['valid_seeds'])==3 for r in b)
    assert manifest['status']=='completed' and manifest['n_model_perturbation_trials']==270
    for r in s:
        matched=[a for a in b if all(a[k]==r[k] for k in ['model','sigma','bins_requested','mask'])]
        v=np.array([float(a[r['metric']]) for a in matched])
        assert len(v)==15 and np.isfinite(v).all()
        assert np.isclose(v.mean(),float(r['mean']),atol=1e-12)
        assert np.isclose(v.std(ddof=1),float(r['sd_images']),atol=1e-12)
        key=f"{float(r['sigma'])}/{int(r['bins_requested'])}/{r['mask']}/{r['model']}/{r['metric']}"
        assert np.allclose(bootstrap_ci(v,key),[float(r['ci95_low']),float(r['ci95_high'])],atol=1e-12)
    for r in paired:
        m={a['model']:float(a['mean']) for a in s if a['metric']=='r_within' and all(
            a[k]==r[k] for k in ['sigma','bins_requested','mask'])}
        assert np.isclose(m['retinexformer']-m['gamma'],float(r['mean_delta']),atol=1e-12)
        sub=[a for a in b if all(a[k]==r[k] for k in ['sigma','bins_requested','mask'])]
        look={(a['model'],a['image']):float(a['r_within']) for a in sub}
        vals=[look['retinexformer',n]-look['gamma',n] for n in names]
        key=f"delta/{float(r['sigma'])}/{int(r['bins_requested'])}/{r['mask']}"
        assert np.allclose(bootstrap_ci(vals,key),[float(r['ci95_low']),float(r['ci95_high'])],atol=1e-12)
    dl={(r['model'],r['image'],r['sigma'],r['seed']):r for r in d}
    assert len(dl)==270
    for r in d:
        g=dl['gamma',r['image'],r['sigma'],r['seed']]
        assert all(r[k]==g[k] for k in ['input_clip_fraction','actual_input_rms'])
    primary=[r for r in b if r['sigma']=='0.01' and r['bins_requested']=='20' and r['mask']=='all']
    pl={(r['model'],r['image']):r for r in primary}
    ql={(r['model'],r['image']):r for r in q}
    primary_export=[]
    for name in names:
        record={'image':name}
        for model in ['gamma','retinexformer']:
            r=pl[model,name]
            for key in ['r_raw','r_within','r_within_sd_seeds','r_within_mean_map']:
                record[f'{model}_{key}']=float(r[key])
            for key in ['mae_rgb','psnr_rgb','base_output_clip_fraction']:
                record[f'{model}_{key}']=float(ql[model,name][key])
        primary_export.append(record)
    save(out/'primary_per_image.csv',primary_export)
    heterogeneity=[]
    for model in ['gamma','retinexformer']:
        v=np.array([float(pl[model,n]['r_within']) for n in names])
        seed=np.array([float(pl[model,n]['r_within_sd_seeds']) for n in names])
        loo=np.array([np.delete(v,i).mean() for i in range(len(v))])
        heterogeneity.append({'model':model,'n_images':len(v),'positive':int((v>0).sum()),
            'negative':int((v<0).sum()),'mean':float(v.mean()),'median':float(np.median(v)),
            'mean_abs_r':float(abs(v).mean()),'sd_images':float(v.std(ddof=1)),
            'min':float(v.min()),'max':float(v.max()),'mean_sd_seeds':float(seed.mean()),
            'max_sd_seeds':float(seed.max()),'leave_one_out_mean_min':float(loo.min()),
            'leave_one_out_mean_max':float(loo.max())})
    save(out/'primary_heterogeneity.csv',heterogeneity)
    clipping=[]
    for sigma in ['0.005','0.01','0.02']:
        record={'sigma':float(sigma)}
        input_by_image=[];output_by_image=[];rms_by_image=[]
        for n in names:
            g=[r for r in d if r['model']=='gamma' and r['sigma']==sigma and r['image']==n]
            ret=[r for r in d if r['model']=='retinexformer' and r['sigma']==sigma and r['image']==n]
            input_by_image.append(np.mean([float(r['input_clip_fraction']) for r in g]))
            rms_by_image.append(np.mean([float(r['actual_input_rms']) for r in g]))
            output_by_image.append(np.mean([float(r['perturbed_output_clip_fraction']) for r in ret]))
        cov=[int(r['pixels'])/240000 for r in b if r['model']=='gamma' and r['sigma']==sigma
             and r['bins_requested']=='20' and r['mask']=='interior_3sigma']
        record.update(input_clip_mean=float(np.mean(input_by_image)),
            input_clip_min_image=float(min(input_by_image)),input_clip_max_image=float(max(input_by_image)),
            actual_rms_mean=float(np.mean(rms_by_image)),
            actual_rms_over_nominal=float(np.mean(rms_by_image)/float(sigma)),
            retinexformer_perturbed_output_clip_mean=float(np.mean(output_by_image)),
            interior_pixel_fraction_mean=float(np.mean(cov)),
            interior_pixel_fraction_min=float(min(cov)),interior_pixel_fraction_max=float(max(cov)))
        clipping.append(record)
    save(out/'clipping_by_sigma.csv',clipping)
    robust=[r for r in s if r['metric']=='r_within' and r['mask']=='all']
    save(out/'all_pixel_robustness.csv',robust)
    evidence={'integrity_checks':'passed','summary_CIs_reconstructed':108,'paired_CIs_reconstructed':18,
        'input_files':{},'manifest':{
        k:manifest[k] for k in ['status','experiment','script_sha256','n_images','n_model_perturbation_trials']},
        'models':manifest['models'],'heterogeneity':heterogeneity,'clipping':clipping,
        'quality':{},'interpretation':[
        'Primary adjusted mean associations are near zero with CIs spanning zero.',
        'Retinexformer primary per-image adjusted correlations include positive and negative associations.',
        'Clipping is measured; the analysis does not isolate its causal contribution.',
        'Three-seed scalar variation does not establish pixelwise sensitivity-map repeatability.',
        'No CPU/MPS numerical-equivalence or raw-data alignment audit is claimed.']}
    for filename in input_names:
        evidence['input_files'][filename]=hashlib.sha256((src/filename).read_bytes()).hexdigest()
    for model in ['gamma','retinexformer']:
        evidence['quality'][model]={key:float(np.mean([float(ql[model,n][key]) for n in names]))
            for key in ['mae_rgb','psnr_rgb','base_output_clip_fraction']}
    # Figures: primary setting was specified before these results were read.
    colors={'gamma':'#356da8','retinexformer':'#d16a35'}
    labels={'gamma':'Gamma','retinexformer':'Retinexformer'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(16,6.5),gridspec_kw={'width_ratios':[.85,1.1,1.45]})
    ax=axes[0]
    for n in names:
        ax.plot([0,1],[float(ql['gamma',n]['psnr_rgb']),float(ql['retinexformer',n]['psnr_rgb'])],
                color='#a5abb1',lw=.85,alpha=.7,marker='o',markersize=3)
    for i,model in enumerate(['gamma','retinexformer']):
        mean=evidence['quality'][model]['psnr_rgb']
        ax.scatter(i,mean,color=colors[model],s=95,zorder=4)
        ax.text(i,mean+.8,f'{mean:.2f}',ha='center',color=colors[model],fontweight='bold')
    ax.set_xticks([0,1],['Gamma','Retinexformer']);ax.set_xlim(-.35,1.35)
    ax.set_ylabel('RGB PSNR (dB)');ax.set_title('A  Reference-based quality',loc='left',fontweight='bold')
    ax.text(.02,.97,'15 matched pairs\nEach line: one image',transform=ax.transAxes,fontsize=9,va='top')
    ax=axes[1];tick=[]
    for y,(model,metric) in enumerate([('gamma','r_raw'),('gamma','r_within'),('retinexformer','r_raw'),('retinexformer','r_within')]):
        r=next(r for r in s if r['model']==model and r['metric']==metric and r['sigma']=='0.01'
               and r['bins_requested']=='20' and r['mask']=='all')
        mean,lo,hi=[float(r[k]) for k in ['mean','ci95_low','ci95_high']]
        ax.errorbar(mean,y,xerr=np.array([[mean-lo],[hi-mean]]),fmt='o',capsize=4,color=colors[model])
        tick.append(labels[model]+('\nRaw' if metric=='r_raw' else '\nAdjusted'))
    ax.set_yticks(range(4),tick);ax.invert_yaxis();ax.axvline(0,color='#777',ls=':',lw=1)
    ax.set_xlim(-.63,.28);ax.set_xlabel('Mean per-image Pearson r\nBars: exploratory 95% image bootstrap CI')
    ax.set_title('B  Primary association',loc='left',fontweight='bold')
    ax=axes[2]
    order=sorted(names,key=lambda n:float(pl['retinexformer',n]['r_within']))
    for model,offset in [('gamma',-.14),('retinexformer',.14)]:
        vals=[float(pl[model,n]['r_within']) for n in order]
        err=[float(pl[model,n]['r_within_sd_seeds']) for n in order]
        ax.errorbar(vals,np.arange(15)+offset,xerr=err,fmt='o',markersize=4,capsize=2,
                    color=colors[model],label=labels[model])
    ax.set_yticks(range(15),order);ax.invert_yaxis();ax.axvline(0,color='#777',ls=':',lw=1)
    ax.set_xlim(-.15,.20);ax.set_xlabel('Within-darkness-bin Pearson r\nBars: SD across 3 seeds (not CI)')
    ax.set_title('C  Image-specific associations',loc='left',fontweight='bold')
    ax.legend(loc='upper right',fontsize=8)
    fig.suptitle('EC601 Experiment 03 | LOL eval15 | Primary: sigma=0.01, 20 bins, all pixels',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.95],w_pad=2)
    for suffix in ['png','pdf']:
        fig.savefig(out/f'Experiment03_results.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    (out/'analysis_checks.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','output':str(out.resolve()),'heterogeneity':heterogeneity,
                      'quality':evidence['quality']},indent=2))


if __name__=='__main__':main()
