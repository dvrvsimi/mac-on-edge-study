"""Regenerate paired paper figures using ESP-NN 1.4.1 and unchanged Pi data."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from analyze_esp32_results import FAMILY_COLORS, FAMILY_LABELS, save_primary_pair_figure

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'paper/figures/generated'

def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})

def grid(ax):
    ax.grid(True,which='major',color='#e0e3e8',linewidth=.8)
    ax.grid(True,which='minor',color='#f4f6f7',linewidth=.5)

def scatter(ax,frame,x,y,sd=None,fit=True):
    assert len(frame)==43 and frame.model.nunique()==43
    for family in FAMILY_COLORS:
        s=frame[frame.family==family]
        if s.empty: continue
        if sd:
            ax.errorbar(s[x],s[y],yerr=s[sd],fmt='o',markersize=6,capsize=2,
                linewidth=.8,color=FAMILY_COLORS[family],alpha=.9)
        else: ax.scatter(s[x],s[y],s=40,color=FAMILY_COLORS[family],alpha=.9)
    ax.set_xscale('log'); ax.set_yscale('log'); grid(ax)
    if fit:
        coeff=np.polyfit(np.log10(frame[x]),np.log10(frame[y]),1)
        xs=np.geomspace(frame[x].min(),frame[x].max(),250)
        ax.plot(xs,10**np.polyval(coeff,np.log10(xs)),color='#20252b',lw=2)

def legend(fig,equality=False):
    handles=[Line2D([],[],marker='o',ls='',color=c,label=FAMILY_LABELS[f]) for f,c in FAMILY_COLORS.items()]
    handles.append(Line2D([],[],color='#20252b',lw=2,label='log-log fit'))
    if equality: handles.append(Line2D([],[],color='#20252b',lw=2,ls='--',label='equality'))
    fig.legend(handles=handles,ncol=4 if equality else 5,frameon=False,
        loc='lower center',bbox_to_anchor=(.5,0),fontsize=9)

def save(fig,name,legend_space=True):
    fig.tight_layout(rect=(0,.17 if legend_space else 0,1,1))
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True); setup()
    esp=pd.read_csv(HERE/'tables/esp32_condition_summary.csv')
    pi_all=pd.read_csv(ROOT/'analysis/raspberry-pi/tables/rpi4_condition_summary.csv')
    pi=pi_all[pi_all.precision=='int8'].copy()
    fig,axes=plt.subplots(1,2,figsize=(14,5.7),sharey=True)
    for ax,frame,title in zip(axes,[pi_all,esp],['(a) Raspberry Pi 4 — 86 conditions','(b) ESP32-S3 — 43 conditions']):
        vals=np.sort(frame.energy_cv_pct)
        ax.scatter(np.arange(1,len(vals)+1),vals,color='#355c7d',s=38)
        ax.set_title(title); ax.set_xlim(0,len(vals)+1); ax.set_ylim(0,8)
        ax.set_xlabel('Condition ordered by repeat CV'); ax.grid(axis='y',color='#e0e3e8')
        ax.axhline(5,color='#ca2266',ls='--',lw=1.5)
        ax.text(.04,.92,f'Median {np.median(vals):.3f}%\nMaximum {vals.max():.3f}%',transform=ax.transAxes,va='top',bbox=dict(boxstyle='round',fc='white',ec='#d5d9df'))
    axes[0].set_ylabel('Net-energy coefficient of variation (%)')
    axes[1].text(.98,5.1/8,'5% reference',transform=axes[1].transAxes,ha='right',color='#ca2266',fontsize=10)
    save(fig,'figure_3_1_platform_repeatability',False)
    for num,col,picol,label in [(2,'MACs','MACs','Deployed-graph MACs per inference'),
        (3,'static_byte_access_proxy','static_byte_access_proxy','Static byte-access proxy (bytes per inference)'),
        (5,'median_latency_mean_ms','latency_median_mean_ms','Mean median invocation latency (ms)')]:
        fig,axes=plt.subplots(1,2,figsize=(14,7.8))
        for ax,frame,x,title in zip(axes,[pi,esp],[picol,col],['(a) Raspberry Pi 4 — INT8','(b) ESP32-S3 — INT8']):
            scatter(ax,frame,x,'energy_mean_uJ','energy_sd_uJ'); ax.set_title(title)
            ax.set_xlabel(label); ax.set_ylabel('Mean net energy (µJ/inference)')
        legend(fig)
        tail={2:'macs',3:'static_bytes',5:'latency'}[num]
        save(fig,f'figure_3_{num}_energy_vs_{tail}')
    primary=pd.read_csv(HERE/'tables/primary_near_mac_cross_platform.csv')
    save_primary_pair_figure(primary,OUT/'figure_3_4_near_mac_comparison.png')
    fig,axes=plt.subplots(1,2,figsize=(14,7.8))
    scatter(axes[0],esp,'rpi_energy_mean_uJ','energy_mean_uJ')
    axes[0].set_title('(a) Raspberry Pi 4 vs ESP32-S3 — INT8')
    axes[0].set_xlabel('Raspberry Pi 4 INT8 energy (µJ/inference)')
    axes[0].set_ylabel('ESP32-S3 INT8 energy (µJ/inference)')
    precision=pi.merge(pi_all[pi_all.precision=='fp32'][['model','energy_mean_uJ']].rename(columns={'energy_mean_uJ':'fp32_energy'}),on='model',validate='one_to_one')
    scatter(axes[1],precision,'fp32_energy','energy_mean_uJ',fit=False)
    lo=min(precision.fp32_energy.min(),precision.energy_mean_uJ.min())
    hi=max(precision.fp32_energy.max(),precision.energy_mean_uJ.max())
    axes[1].plot([lo,hi],[lo,hi],ls='--',color='#20252b',lw=2)
    axes[1].set_title('(b) Raspberry Pi 4 — FP32 vs INT8')
    axes[1].set_xlabel('FP32 energy (µJ/inference)'); axes[1].set_ylabel('INT8 energy (µJ/inference)')
    legend(fig,True); save(fig,'figure_3_6_platform_and_precision')
    paths=list(OUT.glob('figure_3_*'))
    manifest={'esp_nn_version':'1.4.1','sources':{},'outputs':{}}
    for p in [HERE/'tables/esp32_condition_summary.csv',HERE/'tables/primary_near_mac_cross_platform.csv',ROOT/'analysis/raspberry-pi/tables/rpi4_condition_summary.csv',Path(__file__)]:
        manifest['sources'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in paths: manifest['outputs'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (HERE/'paper_figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('paper_figures=6; PNG exports complete')

if __name__=='__main__': main()
