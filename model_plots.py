"""从 modeling.py 导出的汇总表生成可插入报告的图。"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from figures import configure, canvas, BLUE, TEAL, GRAY, INK, ORANGE
from preprocess import ROOT


def read(number):
    return pd.read_csv(next((ROOT / "tables").glob(f"{number}_*.csv")))


def draw():
    configure()
    cv, test, cm = read(12), read(14), read(16)
    fig = canvas("调参前后的验证表现与最终测试结果",
                 "左图用训练集五折平均宏 F1 选参。右图在保留的 758 份问卷上比较，准确率和宏 F1 分别计算。", 5.65)
    axes = fig.subplots(1,2)
    fig.subplots_adjust(left=.125,right=.97,bottom=.12,top=.69,wspace=.35)
    for ax, df, cols, names, title in [
        (axes[0],cv,["原始CV","最优CV"],["调参前","调参后"],"训练集交叉验证"),
        (axes[1],test,["准确率","宏F1"],["准确率","宏 F1"],"测试集")]:
        y = np.arange(4)
        for j,col in enumerate(cols):
            ax.barh(y+(j-.5)*.325,df[col],height=.29,color=[BLUE,TEAL][j],label=names[j])
            for i,v in enumerate(df[col]):
                ax.text(v+.011,i+(j-.5)*.325,f"{v:.3f}",va="center",fontsize=10)
        ax.set(xlim=(0,.73),yticks=y,yticklabels=df["模型"],ylim=(3.5,-.5),xticks=[0,.2,.4,.6])
        ax.grid(axis="x")
        ax.set_title(title,loc="left",y=1.12,weight="bold",fontsize=12)
        ax.legend(loc="lower left",bbox_to_anchor=(-.03,.985),ncol=2,frameon=False,fontsize=10)
    fig.savefig(ROOT/"figures"/"10_调参与测试.png",dpi=180)
    plt.close(fig)
    fig = canvas("各类问卷被判到了哪一组？","行表示真实组别，列表示预测组别。每格上方为份数，下方为本行占比。对角线越深，说明该类召回率越高。",5.0)
    axes=fig.subplots(1,4)
    fig.subplots_adjust(left=.08,right=.975,top=.62,bottom=.115,wspace=.24)
    for j,(ax,name) in enumerate(zip(axes,test["模型"])):
        a=cm[cm["模型"]==name].iloc[:,2:].to_numpy(dtype=int)
        pct=a/a.sum(axis=1,keepdims=True)
        ax.imshow(pct,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(3),xticklabels=["负分","零分","正分"],yticks=range(3),
               yticklabels=["负分","零分","正分"] if j==0 else [""]*3)
        ax.set_title(name,weight="bold",fontsize=12,pad=13)
        ax.tick_params(labelsize=10,pad=6)
        for i,k in np.ndindex(3,3):
            ax.text(k,i,f"{a[i,k]}\n{pct[i,k]:.1%}",ha="center",va="center",fontsize=9.7,
                    color="white" if pct[i,k]>.54 else INK,weight="bold" if i==k else "normal")
    fig.savefig(ROOT/"figures"/"11_混淆矩阵.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()
