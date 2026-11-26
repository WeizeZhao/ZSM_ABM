"""Matched S5.3 network snapshots and animation, replayed from the validation design."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"Figures"
POST=1500
TIMES=(0,250,750,1500)
FRAMES=np.arange(0,POST+1,25)
ARMS=[("Near","Local",0.),("Near","Random",1.),("Far","Local",0.),("Far","Random",1.)]
CM=plt.get_cmap("viridis")
SOURCE="#c52e54"


def layout():
    row,col=np.divmod(np.arange(300),20)
    x=np.where(row%2,19-col,col)
    return np.c_[x+.11*np.sin(2.1*row),-row*1.02+.24*np.sin(1.8*col)]


def draw(ax,g,site,r,norm,xy,size):
    pairs=np.unique(np.sort(np.c_[np.repeat(np.arange(len(g)),g.shape[1]),g.ravel()],axis=1),axis=0)
    ax.add_collection(LineCollection(xy[pairs],colors="#46596c",linewidths=.33,alpha=.074,zorder=0))
    ax.set(xlim=(-.7,19.7),ylim=(-15.1,1.0),aspect="equal");ax.axis("off")
    def scatter(mark,s,edge,lw,order):
        return ax.scatter([],[],s=s,marker=mark,edgecolors=edge,linewidths=lw,zorder=order)
    coop=scatter("o",size,"#5e6470",.28,1)
    comp=scatter("s",size*1.65,"#17202c",.8,2)
    ax.scatter(*xy[site],s=size*3.7,marker="s",edgecolors=SOURCE,facecolors="white",lw=1.45,zorder=3)
    ax.scatter(*xy[site],s=size*1.65,marker="s",edgecolors="#17202c",facecolors=[CM(norm(r[site]))],lw=.65,zorder=4)
    colours=CM(norm(r))
    def update(z):
        for sc,mask in ((coop,~z),(comp,z)):
            mask=mask.copy();mask[site]=False
            sc.set_offsets(xy[mask]);sc.set_facecolors(colours[mask])
    return update


def keys(fig,norm,y,colpos):
    handles=[Line2D([],[],ls="",marker=m,markerfacecolor=f,markeredgecolor=e,markersize=7,
                label=l) for m,f,e,l in [("o","#acb7c1","#4a5260","Cooperate"),("s","#acb7c1","#17202c","Compete"),
                ("s","white",SOURCE,"Permanent competitor (outlined)")]]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,y),ncols=3,frameon=False,fontsize=9)
    cax=fig.add_axes(colpos)
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=CM),cax=cax,orientation="horizontal")
    ticks=[.2,.5,1.,2.,4.]
    cb.locator=FixedLocator(ticks);cb.formatter=FixedFormatter(["0.2","0.5","1","2","4"])
    cb.update_ticks();cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(labelsize=8,length=2);cb.set_label("Resident resources (population mean = 1; log scale)",fontsize=9,labelpad=2)


def static(r,graphs,sites,states,xy,norm):
    fig,axes=plt.subplots(4,4,figsize=(14.2,11.1))
    fig.subplots_adjust(left=.100,right=.988,top=.95,bottom=.112,hspace=.27,wspace=.10)
    for j,t in enumerate(TIMES):
        axes[0,j].set_title("Entry" if not t else f"Round {t:,}",fontsize=13,pad=11,fontweight="bold")
    for i,(arm,nw,_) in enumerate(ARMS):
        for j,t in enumerate(TIMES):
            ax=axes[i,j];z=states[i][t]
            draw(ax,graphs[i],sites[i],r,norm,xy,12)(z)
            ax.text(.5,-.045,f"{z.sum()-1} other competitors",transform=ax.transAxes,ha="center",fontsize=9)
        box=axes[i,0].get_position()
        fig.text(.013,(box.y0+box.y1)/2,f"{'ABCD'[i]}   {arm} entry\n     {nw} network",va="center",fontsize=10)
    keys(fig,norm,.060,[.356,.047,.288,.009])
    for ext in ("pdf","png"):fig.savefig(OUT/f"network_spread_snapshots.{ext}",dpi=185)
    plt.close(fig)


def movie(r,graphs,sites,states,xy,norm):
    fig,axes=plt.subplots(2,2,figsize=(9.8,8.4),dpi=110)
    fig.subplots_adjust(left=.025,right=.975,top=.90,bottom=.155,wspace=.07,hspace=.24)
    title=fig.suptitle("Round 0",fontsize=15,y=.975)
    keys(fig,norm,.081,[.30,.061,.40,.011])
    updates=[];labels=[]
    for i,ax in enumerate(axes.flat):
        arm,nw,_=ARMS[i]
        ax.set_title(f"{'ABCD'[i]}   {arm}-threshold entry | {nw.lower()} network",fontsize=11)
        updates.append(draw(ax,graphs[i],sites[i],r,norm,xy,23))
        labels.append(ax.text(.5,-.04,"",transform=ax.transAxes,ha="center",fontsize=10))
    imgs=[]
    for t in FRAMES:
        title.set_text("Entry" if t==0 else f"Round {t:,}")
        for i in range(4):
            z=states[i][t];updates[i](z);labels[i].set_text(f"{z.sum()-1} other competitors")
        fig.canvas.draw()
        rgb=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3])
        imgs.append(rgb.quantize(colors=192,dither=Image.Dither.NONE))
    imgs[0].save(OUT/"network_spread.gif",save_all=True,append_images=imgs[1:],loop=0,
                 duration=[850]+[170]*(len(imgs)-2)+[1600],optimize=False,disposal=1)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT/"Results/example_networks.npz") as sample:
        r=sample["resources"];g=sample["graphs"];s=sample["entrants"];z=sample["decisions"]
        norm=LogNorm(r.min(),r.max());xy=layout()
        static(r,g,s,z,xy,norm);movie(r,g,s,z,xy,norm)
