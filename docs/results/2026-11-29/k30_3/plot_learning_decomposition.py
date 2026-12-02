"""Export a standalone figure for the prespecified common-source K30-3 stratum."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(run):
    p=json.loads((run/'protocol.json').read_text())
    records=[]
    for f in sorted(run.glob('probe_*.jsonl.gz')):
        with gzip.open(f,'rt') as stream:records.extend(json.loads(line) for line in stream)
    colors=['#555d66','#267b96','#bd773a','#497b59']
    modes=('parent','mean_update','residual_update','native')
    titles=(('lr_front_1000','LR -> Front'),('lf_right_1000','LF -> Right'))
    fig,axs=plt.subplots(2,2,figsize=(12.5,9.5),layout='constrained')
    for col,(profile,title) in enumerate(titles):
        rs=[r for r in records if r['profile']==profile and r['source_profile']=='lr_front_1000'
            and r['source_arm']=='native' and r['boundary']==80 and r['status']['stable_grasp'] and not r['status']['pre_first']]
        assert len(rs)>10
        data=np.array([[r['branches'][mode]['snapshots']['30']['progress_xy_m'][r['goal']]*1000 for mode in modes] for r in rs])
        ax=axs[0,col]
        for y in data:ax.plot(range(4),y,color='#b5bac0',alpha=.22,lw=.65)
        rng=np.random.default_rng(303)
        med=np.median(data,axis=0)
        ci=np.quantile(np.median(data[rng.integers(0,len(data),size=(5000,len(data)))],axis=1),[.025,.975],axis=0)
        for j in range(4):
            ax.errorbar(j,med[j],yerr=[[med[j]-ci[0,j]],[ci[1,j]-med[j]]],fmt='o',color=colors[j],capsize=5,markersize=8)
        ax.axhline(0,color='#777',lw=.7)
        ax.set_xticks(range(4),['Parent new prompt','Mean updated','Residual updated','Late model'])
        ax.set_ylabel('Book progress toward new goal (mm)')
        ax.set_title(f'{title}: same grasped source states (n={len(rs)})',loc='left',fontweight='bold')
        ax.grid(axis='y',alpha=.15)
        ax=axs[1,col]
        begin=np.array([r['branches']['native']['trace']['start']['object'][:2] for r in rs])
        start=begin.mean(axis=0)*1000
        for goal,geom in p['geometry'].items():
            c=np.array(geom['centre'][:2])*1000
            ax.scatter(*c,color='#8b939b',s=45)
            ax.annotate(goal.capitalize(),c,xytext=(5,6),textcoords='offset points',fontsize=10)
        ax.scatter(*start,color='#222',s=30)
        ax.annotate('Common start',start,xytext=(5,-14),textcoords='offset points',fontsize=9)
        labels=dict(parentA='Parent Left',parentB='Parent '+p['profiles'][profile]['old'][1].capitalize(),
                    meanP='Parent mean',meanF='Late mean')
        for mode,color in [('parentA','#999999'),('parentB','#bb9c70'),('meanP','#267b96'),('meanF','#497b59')]:
            delta=np.mean([r['branches'][mode]['snapshots']['30']['book_displacement'][:2] for r in rs],axis=0)*1000
            ax.quiver(start[0],start[1],delta[0],delta[1],angles='xy',scale_units='xy',scale=1,color=color,width=.009,label=labels[mode])
            ax.scatter(start[0]+delta[0],start[1]+delta[1],s=20,color=color)
        ax.set_aspect('equal',adjustable='datalim')
        ax.set_xlabel('World x (mm)');ax.set_ylabel('World y (mm)')
        ax.set_title('Mean book displacement over 30 steps',loc='left')
        ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
    fig.suptitle('K30-3 | Same LR-native states at action 80',fontsize=16,fontweight='bold')
    fig.savefig(run/'learning_decomposition.png',dpi=180)
    fig.savefig(run/'learning_decomposition.svg')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    main(parser.parse_args().run)
