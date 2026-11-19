"""Original paper presentation conventions; frozen numerical values enter unchanged."""
from pathlib import Path
import colorsys
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch,Rectangle
import seaborn as sns

BASE=Path(__file__).resolve().parents[1]
REP_ORDER=['subcell_finetuned_vit','subcell_finetuned_mae','subcell_portable_bg_vit',
           'subcell_portable_rybg_mae','subcell_portable_rbg_mae','subcell_portable_rbg_vit',
           'vit','cytoself','cellprofiler']
DISPLAY={'subcell_finetuned_vit':'SC ft/ViT','subcell_finetuned_mae':'SC ft/MAE',
         'subcell_portable_rbg_mae':'SC rbg/MAE','subcell_portable_rbg_vit':'SC rbg/ViT',
         'vit':'MorphEM','cytoself':'Cytoself','cellprofiler':'CellProfiler'}
PALETTE=dict(zip(REP_ORDER,sns.color_palette('deep',9)))
PB={'Pathogenic':'#CA7682','Benign':'#1D7AAB'}


def configure():
    sns.set_theme(style='white',context='paper',palette='deep')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
                         'axes.labelsize':10,'axes.titlesize':12,'xtick.labelsize':13,
                         'ytick.labelsize':13,'legend.fontsize':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})


def stars(q):return '***' if q<.001 else '**' if q<.01 else '*' if q<.05 else ''


def brackets(ax,settings,heatmap=False):
    groups={}
    for i,(rep,ch) in enumerate(settings):groups.setdefault(rep,[]).append(i)
    if heatmap:bracket_y,text_y=-.6,-1.1
    else:
        low,high=ax.get_ylim();bracket_y=high+.015*(high-low);text_y=high+.03*(high-low)
    for rep,indices in groups.items():
        start,end=(indices[0]+.05,indices[-1]+.95) if heatmap else (indices[0]-.4,indices[-1]+.4)
        color=PALETTE[rep];ax.plot([start,end],[bracket_y,bracket_y],color=color,lw=2,clip_on=False)
        ax.text((start+end)/2,text_y,DISPLAY[rep],ha='left',va='bottom',rotation=50,
                fontsize=12,color=color,fontweight='bold',clip_on=False)


def clinical(rows,settings,statistics,task):
    frame=pd.DataFrame(rows);frame['setup']=frame['representation']+' / '+frame['channel']
    order=[r+' / '+c for r,c in settings]
    fig,ax=plt.subplots(figsize=(9,5.5));fig.subplots_adjust(left=.08,right=.97,top=.81,bottom=.25)
    sns.violinplot(data=frame,x='setup',y='score',order=order,hue='label',hue_order=['Pathogenic','Benign'],
                   split=False,dodge=True,width=.75,palette=PB,cut=0,inner='box',density_norm='width',
                   linewidth=.6,inner_kws={'box_width':3.5,'whis_width':.9,'color':'white'},ax=ax)
    for i,setting in enumerate(settings):
        stat,=[r for r in statistics if r['task']==task and r['predictor']=='clinvar'
               and r['comparison']=='Pathogenic_vs_Benign' and (r['representation'],r['channel'])==setting]
        for label,offset,nkey in [('Pathogenic',-.2,'n_a'),('Benign',.2,'n_b')]:
            values=[r['score'] for r in rows if (r['representation'],r['channel'])==setting and r['label']==label]
            assert len(values)==int(stat[nkey])
            ax.scatter([i+offset],[np.median(values)],marker='_',s=90,linewidths=1.8,color='black',zorder=10)
    np.random.seed(42)  # presentation-only jitter, never used for scores or tests
    sns.stripplot(data=frame,x='setup',y='score',order=order,hue='label',hue_order=['Pathogenic','Benign'],
                  dodge=True,size=1,alpha=.4,palette='dark:black',jitter=.10,ax=ax,legend=False)
    floor=.4 if task=='xgb' else -.5
    low=min(floor,math.floor(float(frame['score'].min())*10)/10)
    ax.set_ylim(low,1);ax.axhline(.5 if task=='xgb' else 0,ls=':',c='black',lw=.7,alpha=.5)
    ax.set_xticks(range(len(settings)),[c for _,c in settings],rotation=45,ha='right',fontsize=13)
    ax.set_xlabel('');ax.set_ylabel('AUROC (T4)' if task=='xgb' else 'mAP norm (T4)')
    ax.legend(title='ClinVar',loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False,fontsize=13,title_fontsize=13)
    brackets(ax,settings)
    for i,setting in enumerate(settings):
        stat,=[r for r in statistics if r['task']==task and r['predictor']=='clinvar' and r['comparison']=='Pathogenic_vs_Benign' and (r['representation'],r['channel'])==setting]
        ax.text(i,1+.002*(1-low),stars(float(stat['MWU_q'])),ha='center',va='top',fontsize=10,fontweight='bold',clip_on=False)
    return fig


def correlation(matrix,settings,task):
    fig,ax=plt.subplots(figsize=(7.45,7.45))
    annotation=np.array([[f'{x:+.2f}' for x in row] for row in matrix])
    sns.heatmap(matrix,annot=annotation,fmt='',cmap='RdBu_r',vmin=-1,vmax=1,center=0,
                xticklabels=[c for _,c in settings],yticklabels=[DISPLAY[r]+' / '+c for r,c in settings],
                linewidths=.4,linecolor='white',square=True,cbar_kws={'label':'Pearson r','shrink':.6},annot_kws={'fontsize':7},ax=ax)
    ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(axis='y',rotation=0,labelsize=13)
    ax.tick_params(axis='x',labelsize=13)
    for label in ax.get_xticklabels():label.set_rotation(45);label.set_ha('right');label.set_rotation_mode('anchor')
    brackets(ax,settings,True);fig.tight_layout();return fig


def hpa(values,settings,locations,lookup,counts):
    fig,ax=plt.subplots(figsize=(9,4.48))
    annotation=np.array([[stars(float(lookup[s,loc]['corrected_p_value_hpa']))+'\n'+f'{values[i,j]:.2f}'
                          for j,loc in enumerate(locations)] for i,s in enumerate(settings)])
    sns.heatmap(values,annot=annotation,fmt='',cmap='Reds',vmin=0,vmax=max(.05,float(values.max())),
                linewidths=.4,linecolor='white',xticklabels=[loc.split('_')[0] for loc in locations],
                yticklabels=[DISPLAY[r]+' / '+c for r,c in settings],annot_kws={'fontsize':5},
                cbar_kws={'label':'Norm mAP','shrink':.7},ax=ax)
    ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(axis='y',rotation=0,labelsize=11)
    ax.tick_params(axis='x',rotation=45,labelsize=11)
    for label in ax.get_xticklabels():label.set_ha('right')
    top=ax.secondary_xaxis('top');top.set_xticks(np.arange(len(locations))+.5)
    top.set_xticklabels([f'n={counts[loc]}' for loc in locations],fontsize=5);top.tick_params(axis='x',length=0,pad=2)
    fig.tight_layout();return fig


def control_axes(channels):
    return plt.subplots(1,len(channels),figsize=(4.2*len(channels),3.5),squeeze=False,layout='constrained')


def control_panel(ax,variants,controls,threshold,task,channel):
    values=variants+controls;low=math.floor(min(values)*10)/10
    low=min(.3,low) if task=='xgb' else min(-.25,low)
    bins=np.linspace(low,1,31)
    for group,color,label in [(controls,'#1f77b4','Control' if task=='xgb' else 'Control LOO'),
                              (variants,'#ff7f50','Experimental')]:
        density,edges=np.histogram(group,bins=bins,density=True)
        assert abs(float(np.sum(density*np.diff(edges)))-1)<1e-12
        ax.hist(group,bins=bins,density=True,alpha=.5,color=color,label=f'{label} (n={len(group)})')
    ax.axvline(threshold,color='#2925a9',ls='--',lw=1.5,label=f'p95={threshold:.3f}')
    ax.set(xlabel='AUROC' if task=='xgb' else 'mAP_vs_ref_norm',ylabel='Density',title=channel,xlim=(low,1))
    ax.legend(loc='upper left',fontsize=8);ax.spines['top'].set_visible(True);ax.spines['right'].set_visible(True)
    ax.tick_params(labelsize=10)


def shap(rows,channel):
    fig,ax=plt.subplots(figsize=(11,6.5),layout='constrained')
    values=np.array([float(r['mean_absolute_logit_SHAP']) for r in rows]);low=np.array([float(r['CI_lower']) for r in rows]);high=np.array([float(r['CI_upper']) for r in rows])
    ax.barh(range(10),values,xerr=[values-low,high-values],color='#4c72b0',ecolor='#555555',capsize=2,error_kw={'elinewidth':1})
    # feature names at 13 pt (10 pt before 2026-11-18); the figure size is unchanged, constrained layout narrows the bars
    ax.set_yticks(range(10),[r['feature'] for r in rows],fontsize=13);ax.invert_yaxis();ax.tick_params(axis='x',labelsize=10)
    ax.set_xlabel('mean(|SHAP|) across classifiers (95% CI, bootstrap)');ax.set_title('Top 10 CellProfiler features, '+channel)
    ax.grid(axis='x',color='#cccccc',lw=.5,alpha=.4);ax.set_axisbelow(True)
    ax.spines['top'].set_visible(True);ax.spines['right'].set_visible(True);return fig


def topk(rows):
    fig,ax=plt.subplots(figsize=(7,4.5))
    base=PALETTE['cellprofiler']
    for ch in ['ALL','GFP']:
        h,l,s=colorsys.rgb_to_hls(*mcolors.to_rgb(base));color=colorsys.hls_to_rgb(h,max(.05,l-(.3 if ch=='GFP' else 0)),s)
        style='-' if ch=='ALL' else (0,(5,2))
        data=[r for r in rows if r['channel']==ch and r['rule']=='any'];points=sorted([r for r in data if r['K']!='ALL'],key=lambda r:int(r['K']));full,=[r for r in data if r['K']=='ALL']
        ax.plot([int(r['K']) for r in points],[float(r['F1']) for r in points],marker='o',ms=4,color=color,ls=style,lw=1.5,label='CellProfiler / '+ch)
        ax.axhline(float(full['F1']),color=color,ls=style,lw=.8,alpha=.55)
    from matplotlib.ticker import FixedLocator,FuncFormatter
    ax.set_xscale('log');ax.xaxis.set_major_locator(FixedLocator([5,10,25,100,250,1000]));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{int(v)}'));ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set(xlabel='Top-K XGBoost-important features (K, log scale)',ylabel='ClinVar P/B F1',ylim=(0,.65))
    ax.set_title('ClinVar P/B F1 vs K — PA mAP, top-K XGB-important features (T4, empirical)',fontsize=11)
    ax.axhline(0,color='grey',ls=':',lw=.6,alpha=.5);ax.legend(fontsize=8);ax.grid(True,which='both',ls=':',lw=.4,alpha=.5);fig.tight_layout();return fig


def plate(rows,plate_name):
    colors={'disease_wt':'#8da0cb','allele':'#fc8d62','NC':'#66c2a5','PC':'#ffd92f','TC':'#e5c494','cNC':'#66c2a5','cPC':'#ffd92f'}
    fig,ax=plt.subplots(figsize=(14.7,10.8),layout='constrained')
    for y in range(16):
        for x in range(24):ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor='#cccccc',edgecolor='white',lw=.7))
    for r in rows:
        x=int(r['Metadata_Well'][1:])-1;y=ord(r['Metadata_Well'][0])-65
        ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=colors[r['Metadata_node_type']],edgecolor='white',lw=.7))
        identity=r['Metadata_gene_allele'];parts=identity.split('_',1);label='\n'.join(parts)
        ax.text(x,y,label,ha='center',va='center',fontsize=4)
    ax.set(xlim=(-.5,23.5),ylim=(15.5,-.5),title=plate_name+' (observed retained cells)')
    ax.set_xticks(range(24),range(1,25));ax.set_yticks(range(16),list('ABCDEFGHIJKLMNOP'));ax.xaxis.tick_top();ax.tick_params(length=0,labelsize=9);ax.set_aspect('equal')
    legend=[('Reference','#8da0cb'),('Variant','#fc8d62'),('NC / cNC','#66c2a5'),('PC / cPC','#ffd92f'),('TC','#e5c494'),('No retained cells','#cccccc')]
    ax.legend(handles=[Patch(color=c,label=n) for n,c in legend],ncol=6,loc='upper center',bbox_to_anchor=(.5,-.025),frameon=False,fontsize=9);return fig


def overview():
    asset=BASE/'style-assets/original-overview.png'
    expected=json.loads((BASE/'style-assets/manifest.json').read_text())['original_overview_sha256']
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==expected
    image=plt.imread(asset);height,width=image.shape[:2]
    # Original manuscript's TeX trim: left0, bottom4.5cm, right0, top2.5cm.
    top=2.5*72/2.54;bottom=4.5*72/2.54
    fig=plt.figure(figsize=(width/200,(height-top-bottom)/200),facecolor='white');ax=fig.add_axes([0,0,1,1]);ax.imshow(image,interpolation='nearest')
    ax.set_xlim(-.5,width-.5);ax.set_ylim(height-bottom-.5,top-.5);ax.axis('off');return fig
