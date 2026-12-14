from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(out):
    out=Path(out); df=pd.read_csv(out/'comparison.csv'); title=f'{df.dataset.iloc[0]} / {df.model.iloc[0]} (held-out test)'
    ax=df.set_index('mode')[['macro_f1','gmean','pr_auc','feature_reduction']].plot.bar(figsize=(9,4),rot=0)
    ax.set_ylim(0,1.05); ax.set_title(title); ax.set_ylabel('Fraction'); ax.figure.tight_layout(); ax.figure.savefig(out/'ablation.png',dpi=160); plt.close(ax.figure)
    fig,ax=plt.subplots(figsize=(7,4)); x=df.feature_reduction*100; y=df.macro_f1
    ax.scatter(x,y)
    for i,row in df.iterrows(): ax.annotate(row['mode'],(x[i],y[i]),xytext=(4,5),textcoords='offset points')
    keep=[i for i in df.index if not ((x>=x[i])&(y>=y[i])&((x>x[i])|(y>y[i]))).any()]
    keep=sorted(keep,key=lambda i:x[i]); ax.plot(x[keep],y[keep],'--',label='Non-dominated observed points'); ax.set(xlabel='Feature reduction (%)',ylabel='Macro-F1',title=title); ax.legend(); fig.tight_layout(); fig.savefig(out/'pareto.png',dpi=160); plt.close(fig)
    if (out/'updates.csv').exists():
        df=pd.read_csv(out/'updates.csv'); fig,ax=plt.subplots()
        for mode,g in df.groupby('mode'): ax.plot(g['update'],g['value_loss'],label=mode)
        ax.set(xlabel='PPO update',ylabel='Critic MSE'); ax.legend(); fig.tight_layout(); fig.savefig(out/'critic_loss.png',dpi=160); plt.close(fig)
