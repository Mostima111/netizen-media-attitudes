"""用分析表重绘报告中的图 1 至图 6。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
src = ROOT / "tables"
out = ROOT / "figures" / "report"


def table(i):
    file = next(src.glob(f"{i:02d}_*.csv"), None)
    if file is None:
        raise FileNotFoundError(f"缺少表 {i}，请先按 README 顺序完成三个分析步骤。")
    return pd.read_csv(file)


def plot_fonts():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chinese = ["SimSun", "Noto Sans SC", "Microsoft YaHei", "PingFang SC",
               "Noto Sans CJK SC", "Source Han Sans SC", "SimHei",
               "WenQuanYi Micro Hei", "Songti SC"]
    for font in chinese:
        if font in installed:
            return ["Times New Roman" if "Times New Roman" in installed else "DejaVu Serif", font]
    raise RuntimeError("需要一种中文字体，例如 Noto Sans CJK SC。")


def save(fig,name):
    file=out/(name+'.png')
    fig.savefig(file,dpi=450,facecolor='white')
    plt.close(fig)
    print(f'已生成 {file.name}')

def draw():
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':plot_fonts(),'font.size':9.3,'axes.labelsize':9.4,'xtick.labelsize':9,
                         'ytick.labelsize':9,'axes.linewidth':.6,'legend.frameon':False,
                         'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':3,'ytick.major.size':3,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.grid':False,'axes.axisbelow':True,
                         'axes.edgecolor':'#333333','text.color':'#191919','axes.unicode_minus':True,
                         'mathtext.fontset':'stix','grid.linewidth':.45,'grid.color':'#dedede'})
    ink='#262626'
    navy='#23486a'
    light='#d7e3ec'
    mid='#83a5bf'
    alt='#904d2d'
    # 1. frequencies at each observed score
    d=table(3)
    n=d['人数'].values
    t=np.round(d['得分'].values,2)
    assert sum(n)==3788
    fig,ax=plt.subplots(figsize=(5.35,1.95))
    fig.subplots_adjust(left=.114,bottom=.235,right=.986,top=.968)
    ax.bar(t,n,width=.171,color=mid,edgecolor=navy,linewidth=.55)
    ax.set_xlim(-2.13,2.13);ax.set_xticks(np.linspace(-2,2,11))
    ax.set_xticklabels([('%.1f'%v).replace('-','−') if v else '0' for v in np.linspace(-2,2,11)])
    ax.set_ylim(0,800);ax.set_yticks([0,200,400,600,800])
    ax.set_xlabel('政治态度综合得分',labelpad=2);ax.set_ylabel('人数',labelpad=3);ax.grid(axis='y')
    for a,b in zip(t,n):
        ax.text(a,b+10,str(b),fontsize=8.2,ha='center',va='bottom')
    save(fig,'fig01_score')
    # 2. selected channels, same units
    fig,ax=plt.subplots(figsize=(3.08,2.4))
    fig.subplots_adjust(left=.195,bottom=.193,right=.944,top=.80)
    d=table(6)
    for j,(s,m,c,ls) in enumerate([('国内电视广播','o',navy,'-'),('手机新闻客户端','s',ink,'--'),('短视频','^',alt,'-.')]):
        rows=d.loc[d.渠道==s]
        ax.plot(rows.频率,rows.态度均分,marker=m,color=c,label=s,ls=ls,lw=1.12,ms=4.2,markeredgewidth=.8,mfc='white' if j==1 else c)
    ax.set_xlim(.8,5.2);ax.set_ylim(-.37,-.04);ax.set_yticks([-.35,-.30,-.25,-.20,-.15,-.10,-.05])
    ax.set_xticks([1,2,3,4,5],['从不','很少','偶尔','经常','每天'])
    ax.set_xlabel('使用频率',labelpad=3); ax.set_ylabel('政治态度平均得分',labelpad=3)
    ax.grid(axis='y')
    leg=ax.legend(*[ [row[0],row[2],row[1]] for row in ax.get_legend_handles_labels() ], loc='lower center',bbox_to_anchor=(.45,1.03),ncol=2,fontsize=8.55,
                  handlelength=1.9,labelspacing=.35,columnspacing=.85,borderaxespad=0,borderpad=.15,handletextpad=.55)
    save(fig,'fig02_frequency')
    # 3. high and less frequent users of each channel
    fig,ax=plt.subplots(figsize=(3.08,2.4))
    fig.subplots_adjust(left=.342,bottom=.193,right=.946,top=.861)
    d=table(5).sort_values('高频组均分')
    names=[{'个人及非政府微博':'非政府微博','境外及港台中文媒体':'境外及港台中文媒体'}.get(s,s) for s in d.渠道]
    y=np.arange(11)
    a,b=d['高频组均分'].values,d['非高频组均分'].values
    ax.hlines(y,np.minimum(a,b),np.maximum(a,b),color='#989898',lw=.82)
    ax.scatter(a,y,s=17,facecolor=navy,edgecolor=navy,label='高频组',zorder=4,linewidths=.58)
    ax.scatter(b,y,s=16,marker='s',facecolor='white',edgecolor=ink,label='非高频组',zorder=3,linewidths=.8)
    ax.set_yticks(y,names,fontsize=7.55);ax.set_ylim(10.55,-.60)
    ax.tick_params(axis='y',length=0,pad=2.6)
    ax.set_xticks([-.28,-.24,-.20,-.16,-.12])
    ax.set_xlim(-.29,-.116);ax.tick_params(axis='x',labelsize=8.25)
    ax.set_xlabel('政治态度平均得分',labelpad=3);ax.grid(axis='x')
    ax.legend(loc='lower center',bbox_to_anchor=(.43,1.025),ncol=2,fontsize=8.65,columnspacing=1.1,borderpad=.3,borderaxespad=0,handlelength=1.3,handletextpad=.3)
    save(fig,'fig03_highfreq')
    # 4. standardized K-means, diagnostics
    fig,axes=plt.subplots(1,2,figsize=(6.20,1.93))
    fig.subplots_adjust(left=.123,bottom=.236,right=.98,top=.96,wspace=.52)
    d=table(8)
    for j,(a,col) in enumerate(zip(axes,['簇内平方和','平均轮廓系数'])):
        k=d['K'].to_numpy()[j:];v=d[col].to_numpy()[j:]
        a.plot(k,v,color=navy,marker='o',ms=4.35,markeredgewidth=.8,lw=1.1,mfc='white')
        a.set_xticks(k);a.set_xlabel('聚类数 K',labelpad=2.3);a.set_ylabel(col,labelpad=3.2);a.grid(axis='y')
        if j==0:
            a.set_ylim(20500,43800);a.set_yticks([22000,27000,32000,37000,42000])
        else:
            a.set_ylim(.09,.22);a.set_yticks([.1,.125,.15,.175,.2])
            for k0 in [2,4]:
                v0=d.loc[d.K==k0,col].item()
                a.annotate(f'{v0:.3f}',xy=(k0,v0),xytext=(4,4),textcoords='offset points',fontsize=8.6)
    save(fig,'fig04_kmeans')
    # 5. sensitivity to class imbalance
    d=table(19)
    d=d[d.模型=='随机森林']
    fig,ax=plt.subplots(figsize=(5.38,2.18))
    fig.subplots_adjust(left=.11,bottom=.143,right=.986,top=.83)
    for i,(s,c,h) in enumerate(zip(['不处理','类别加权','随机上采样'],[light,mid,navy],['','///',''])):
        v=d[d.处理方式==s][['负分召回率','零分召回率','正分召回率']].to_numpy()[0]*100
        x=np.arange(3)+(i-1)*.236
        ax.bar(x,v,.215,color=c,edgecolor='#253849',lw=.6,hatch=h,label=s)
        for xx,u in zip(x,v):ax.text(xx,u+1.25,f'{u:.1f}',ha='center',va='bottom',fontsize=9.1)
    ax.grid(axis='y');ax.set_ylim(0,101);ax.set_yticks(np.arange(0,101,20))
    ax.set_xlim(-.49,2.49);ax.set_xticks(range(3),['负分组（452 人）','零分组（139 人）','正分组（167 人）'])
    ax.set_ylabel('召回率（%）',labelpad=2.6)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.012),ncol=3,borderaxespad=0,columnspacing=2.1,handlelength=1.65,fontsize=9.3)
    save(fig,'fig05_recall')
    # 6. control variables, counts with common scale
    d=table(29)
    d=d[(d.选参规则=='各自按宏F1选参')&(d.模型=='随机森林')&(d.特征数==17)]
    fig,axes=plt.subplots(1,3,figsize=(6.19,2.26))
    fig.subplots_adjust(left=.12,right=.99,bottom=.206,top=.852,wspace=.224)
    cm=LinearSegmentedColormap.from_list('blues',['#f7fafc','#adcade','#204566'])
    for i,(s,ax) in enumerate(zip(['不处理','类别加权','随机上采样'],axes)):
        z=d.loc[d.处理方式==s,['预测负分','预测零分','预测正分']].to_numpy()
        ax.imshow(z,cmap=cm,vmin=0,vmax=430,aspect='equal')
        for (a,b),num in np.ndenumerate(z):
            ax.text(b,a,str(num),ha='center',va='center',fontsize=11,color='white' if num>335 else 'black')
        for j in [.5,1.5]:
            ax.axhline(j,c='#92a5b7',lw=.55);ax.axvline(j,c='#92a5b7',lw=.55)
        for p in ax.spines.values():p.set_visible(True);p.set_color('#768da0')
        ax.tick_params(length=0,pad=4)
        ax.set_xticks([0,1,2],['负分','零分','正分']);ax.set_yticks([0,1,2],['负分','零分','正分'] if i==0 else ['','',''])
        ax.set_title(s,fontsize=10,pad=5);ax.set_xlabel('预测组别',labelpad=4)
        if not i: ax.set_ylabel('实际组别',labelpad=4)
    save(fig,'fig06_confusion')


if __name__ == "__main__":
    draw()
