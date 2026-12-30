"""根据控制变量实验的汇总结果，画出准确率变化和各组的识别差异。"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from figures import configure, canvas, INK, BLUE, TEAL, ORANGE, GRAY, GRID
from model_plots import read
from controls import POLICIES
from modeling import CLASSES
from resampling import METHODS
from preprocess import ROOT


def accuracy_plot(tab):
    fig = canvas("加入六个变量后，测试准确率提高了多少？",
                 "两组输入分别按五折平均宏 F1 选参。每行比较同一批 758 份测试问卷，右侧横线为配对重抽样的 95% 区间。", 7.1)
    ax = fig.add_axes([.603, .165, .35, .628])
    ys = np.array([0, 1, 2, 3.62, 4.62, 5.62, 7.24, 8.24, 9.24])
    ax.set(ylim=(9.92,-.65), yticks=[], xlim=(-5,9), xticks=[-4,-2,0,2,4,6,8])
    ax.grid(axis="x", alpha=.7)
    ax.axvline(0, color=GRAY, lw=1.25)
    ax.tick_params(axis="x", labelsize=10)
    ax.text(.5,1.04,"准确率变化（百分点）",transform=ax.transAxes,
            color=INK,weight="bold",ha="center")
    headings=[(.044,"模型"),(.14,"处理方式"),(.318,"11 项"),(.405,"17 项"),(.49,"变化"),(.566,"净增份数")]
    for x,label in headings:
        fig.text(x,.818,label,weight="bold",ha="left" if x<.2 else "right",fontsize=10.8)
    for yy in [2.81,6.43]:
        ax.plot([-1.6,1],[yy,yy], transform=ax.get_yaxis_transform(), clip_on=False, color=GRID,lw=.9)
    for i, (_,row) in enumerate(tab.iterrows()):
        y = ys[i]
        delta = row["变化百分点"]
        col = TEAL if delta>0 else ORANGE
        label_y = .165 + .628*(9.92-y)/10.57
        if i%3==0:
            fig.text(.044,label_y,row["模型"],weight="bold",va="center")
        fig.text(.14,label_y,row["处理方式"],va="center",color=GRAY)
        for x,field in [(.318,"原准确率"),(.405,"新准确率")]:
            fig.text(x,label_y,f"{row[field]:.2%}",va="center",ha="right")
        fig.text(.49,label_y,f"{delta:+.2f}",color=col,va="center",ha="right",weight="bold")
        fig.text(.566,label_y,f"{row['净增']:+d}",va="center",ha="right",color=col)
        ax.plot([row["差值下限百分点"],row["差值上限百分点"]],[y,y],color=col,alpha=.8,lw=2)
        ax.scatter(delta,y,s=68,c=col,edgecolors="white",zorder=3)
    fig.text(.044,.05,"11 项为信息渠道使用频率。17 项额外包含年龄段、性别、受教育程度、政治面貌、政治兴趣和政治认知自评。",color=GRAY,fontsize=10.5)
    return fig


def group_plot(cm):
    forest = cm[(cm["选参规则"]==POLICIES[0]) & (cm["模型"]=="随机森林")]
    fig=canvas("随机森林的准确率提高，哪些组受益？",
               "按各组实际问卷数计算召回率。点旁的数字是答对份数，右侧为加入六个变量后多答对或少答对的份数。", 6.5)
    axes = fig.subplots(1,3)
    fig.subplots_adjust(left=.14,right=.915,top=.675,bottom=.145,wspace=.55)
    handles=[Line2D([], [], color=c, marker="o", ms=8, ls="None", markerfacecolor=face,
                    markeredgewidth=1.8, label=lab)
             for c,face,lab in [(BLUE,"white","11 项渠道"),(TEAL,TEAL,"渠道加六个变量")]]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.025,.844),ncol=2,frameon=False,handletextpad=.24)
    for j, (ax, label) in enumerate(zip(axes,CLASSES)):
        t=forest[forest["真实组别"]==label]
        n=int(t[["预测"+c for c in CLASSES]].iloc[0].sum())
        ax.set(xlim=(0,100), xticks=[0,25,50,75,100], ylim=(2.42,-.5),yticks=[0,1,2],
               xticklabels=["0","25","50","75","100%"])
        ax.tick_params(labelleft=j==0, labelsize=10, pad=7)
        if j==0:
            ax.set_yticklabels(METHODS, fontsize=11)
        ax.grid(axis="x",alpha=.8)
        ax.set_title(f"{label}组（{n} 份）",weight="bold",fontsize=12.4,pad=13)
        for i,method in enumerate(METHODS):
            row=t[t["处理方式"]==method].set_index("特征数")
            old,new = [int(row.loc[size,"预测"+label]) for size in (11,17)]
            a,b=100*old/n,100*new/n
            ax.plot([a,b],[i-.11,i+.11],color="#96B1BF",lw=1.6)
            for x,y,count,c,fill in [(a,i-.11,old,BLUE,"white"),(b,i+.11,new,TEAL,TEAL)]:
                ax.scatter(x,y,s=64,edgecolors=c,facecolors=fill,lw=1.8,zorder=3)
                ax.text(x+5 if x<78 else x-5, y, str(count), color=c,va="center",
                        ha="left" if x<78 else "right",fontsize=10.5)
            change = new-old
            ax.text(1.18,i,f"{change:+d}",transform=ax.get_yaxis_transform(),
                    color=TEAL if change>=0 else ORANGE, ha="right",va="center",weight="bold",fontsize=11.5)
    fig.text(.04,.035,"每种处理方式都在训练集内分别按宏 F1 调参。三组答对份数的变化相加，得到该方案的总增减。",color=GRAY,fontsize=10)
    return fig


def draw():
    configure()
    output = ROOT/"figures"
    output.mkdir(exist_ok=True)
    for filename, fig in [("14_增加控制变量前后的准确率",accuracy_plot(read(25))),
                          ("15_随机森林各组识别变化",group_plot(read(29)))]:
        fig.savefig(output/(filename+".png"),dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    draw()
