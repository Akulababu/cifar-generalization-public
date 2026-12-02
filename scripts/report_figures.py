from pathlib import Path
import sys, csv, math, json, statistics
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.collections import PathCollection, LineCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar

import argparse
import formal_figures as src

parser = argparse.ArgumentParser(description="Render the two report-layout figures from the frozen numerical inputs.")
parser.add_argument("--out", required=True, type=Path, help="A new output directory.")
out = parser.parse_args().out
WORK = Path(__file__).resolve().parents[1] / 'results/analysis'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'savefig.dpi':320})
data,sha=src.load_analysis(WORK/'formal_saved_prediction_analysis.json')
authors=src.load_authors(WORK/'author_model_counts.csv')
residuals=src.load_residuals(WORK/'recht_residuals.txt',sha)
src.build_rows(data,*residuals)
with (WORK / 'author_model_counts.csv').open(encoding='utf-8', newline='') as stream:
    author_counts = sorted((int(row['correct_old']) / int(row['n_old']), int(row['correct_new']) / int(row['n_new'])) for row in csv.DictReader(stream))
np.testing.assert_allclose(authors,author_counts,rtol=0,atol=1e-14)

def read_csv(name):
 with (WORK/'report'/name).open(encoding='utf-8') as f: return list(csv.DictReader(f))
runs=read_csv('runs.csv'); pairs=read_csv('pair_seeds.csv'); group_summaries=read_csv('groups.csv'); pair_summaries=read_csv('pairs.csv')
assert len(runs)==20 and len(pairs)==10
def values(rows,key): return np.array([100*float(r[key]) for r in rows])
def group(model,policy=None):
 return sorted([r for r in (runs if policy else pairs) if r['model']==model and (not policy or r['policy']==policy)],key=lambda r:int(r['seed']))
def xy(rows):
 return np.stack([values(rows,'old_accuracy'),values(rows,'new_accuracy')],axis=1)
def check(a,b): np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=1e-11)
def dots(ax): return [c for c in ax.collections if isinstance(c,PathCollection)]
def verify_old(ax,az):
 check(dots(ax)[0].get_offsets(),np.array(author_counts)*100)
 check(dots(az)[0].get_offsets(),np.array(author_counts)*100)
 for sc,(m,p) in zip(dots(ax)[1:],[(m,p) for m in src.MODELS for p in src.POLICIES],strict=True):
  check(sc.get_offsets(),xy(group(m,p)))
 for sc,p in zip(dots(az)[1:],src.POLICIES,strict=True): check(sc.get_offsets(),xy(group('r18',p)))
 check(ax.lines[0].get_xdata(),ax.lines[0].get_ydata())
 norm=statistics.NormalDist()
 for line in [*ax.lines[1:],*az.lines]:
  check(line.get_ydata(),[100*norm.cdf(src.FIT_A+src.FIT_B*norm.inv_cdf(v/100)) for v in line.get_xdata()])
 check([min(ax.lines[1].get_xdata()),max(ax.lines[1].get_xdata())],[100*author_counts[0][0],100*author_counts[-1][0]])
 assert [(line.get_linestyle()) for line in ax.lines]==['--','-',':',':']
 roi=ax.patches[0]
 check([roi.get_x(),roi.get_x()+roi.get_width()],az.get_xlim());check([roi.get_y(),roi.get_y()+roi.get_height()],az.get_ylim())
 print('Fig1 ranges:',ax.get_xlim(),ax.get_ylim(),az.get_xlim(),az.get_ylim())
def verify_gap(ax,az):
 for a,sc,ct,rows,key,summary,mkey,skey in [
  *[(ax,sc,ct,group(m,p),'gap_old_minus_new',summary,'gap_mean','gap_sd') for sc,ct,(m,p),summary in zip(dots(ax),ax.containers,[(m,p) for m in src.MODELS for p in src.POLICIES],group_summaries,strict=True)],
  *[(az,sc,ct,group(m),'delta_gap',summary,'delta_gap_mean','delta_gap_sd') for sc,ct,m,summary in zip(dots(az),az.containers,src.MODELS,pair_summaries,strict=True)]
 ]:
  pts=values(rows,key)
  check(sc.get_offsets()[:,1],pts)
  mean,sd=statistics.mean(pts),statistics.stdev(pts)
  check([mean,sd],100*np.array([float(summary[mkey]),float(summary[skey])]))
  marker,caps,bars=ct.lines
  check(marker.get_ydata(),[mean]);check(bars[0].get_segments()[0][:,1],[mean-sd,mean+sd])
  for cap in caps: cap.set_markeredgecolor(marker.get_color());cap.set_markeredgewidth(.8)
 for m in src.MODELS:
  check(values(group(m),'delta_gap'),values(group(m,'jitter'),'gap_old_minus_new')-values(group(m,'base'),'gap_old_minus_new'))
 print('FigB1 ranges:',ax.get_xlim(),ax.get_ylim(),az.get_xlim(),az.get_ylim())
def mark(shape,color,ms=5.7):
 return Line2D([],[],linestyle='none',marker=shape,markersize=ms,color=color,markeredgewidth=.45,markeredgecolor='white')
def rule(style,color):
 return Line2D([],[],linestyle=style,color=color,lw=1.2)
def place(ax,coords,total_h):
 x,y,w,h=coords;ax.set_position([x/423,y/total_h,w/423,h/total_h])
def style(ax):
 ax.tick_params(labelsize=8.5,length=3,pad=2)
 ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
 ax.xaxis.labelpad=2;ax.yaxis.labelpad=3
 ax.spines['left'].set_color('#66655f');ax.spines['bottom'].set_color('#66655f')
 ax.set_axisbelow(True)
def panel(ax,title):
 ax.set_title(title,fontsize=9.25,loc='left',pad=4,weight='semibold')
def legend(fig,handles,labels,columns,bottom):
 return fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,bottom),ncol=columns,fontsize=8.5,frameon=False,handler_map={ErrorbarContainer:HandlerErrorbar(yerr_size=.82)},handlelength=1.55,handletextpad=.43,columnspacing=.68,borderaxespad=0,borderpad=.1,labelspacing=.56)
def callback(fig,out,stem):
 ax,az=fig.axes;oldlims=[a.axis() for a in (ax,az)]
 for a in (ax,az):style(a)
 if stem=='fig_old_vs_new':
  verify_old(ax,az)
  H=180;fig.set_size_inches(423/72,H/72)
  ax.get_legend().remove()
  place(ax,(35,63,216,101),H);place(az,(289,63,126,101),H)
  panel(ax,'(a)  All runs');panel(az,'(b)  ResNet-18 detail')
  for a in (ax,az):a.set_xlabel('CIFAR-10 test accuracy (%)')
  ax.xaxis.set_major_locator(MultipleLocator(5));ax.yaxis.set_major_locator(MultipleLocator(10))
  az.xaxis.set_major_locator(MultipleLocator(.5));az.yaxis.set_major_locator(MultipleLocator(1))
  ax.lines[0].set_color('#827f78')
  handles=[mark('o',src.COLOR['cnn']),mark('^',src.COLOR['cnn']),mark('o',src.COLOR['r18']),mark('^',src.COLOR['r18']),mark('o',src.AUTHOR_COLOR),rule('-',src.FIT_COLOR),rule(':',src.FIT_COLOR),rule('--','#827f78')]
  labels=['Small CNN, baseline','Small CNN, ColorJitter','ResNet-18, baseline','ResNet-18, ColorJitter','Recht et al. (30)','Probit fit','Extrapolation','Equal accuracy']
  leg=legend(fig,handles,labels,4,.023)
 else:
  verify_gap(ax,az)
  H=188;fig.set_size_inches(423/72,H/72)
  place(ax,(32,66,232,103),H);place(az,(306,66,109,103),H)
  panel(ax,'(a)  Original minus v6');panel(az,'(b)  Paired change')
  ax.set_ylabel('Accuracy gap (pp)');az.set_ylabel('Change in gap (pp)')
  ax.yaxis.set_major_locator(MultipleLocator(2));az.yaxis.set_major_locator(MultipleLocator(1))
  # Dummy handle reuses the real graph's errorbar symbol, drawn in neutral ink.
  size_handles=[mark('o','#494944',3.6),ax.errorbar([],[],yerr=[],fmt='o',color='#474742',ms=5.5,elinewidth=1,capsize=2.7)]
  handles=[mark('o','#494944'),mark('^','#494944'),mark('D','#494944',4.8),*size_handles]
  labels=['Baseline','ColorJitter','Paired difference','One seed','Mean ± sample SD']
  leg=legend(fig,handles,labels,5,.075)
 for o,a in zip(oldlims,(ax,az)):check(a.axis(),o)
 fig.canvas.draw()
 ren=fig.canvas.get_renderer(); lg=leg.get_window_extent(ren);figbox=fig.bbox
 print('legend bbox (pt)', lg.bounds, figbox.bounds);assert lg.x0>=figbox.x0 and lg.x1<=figbox.x1 and lg.y0>=figbox.y0
 for a in (ax,az):
  texts=[a.title,a._left_title,a.xaxis.label,a.yaxis.label,*a.get_xticklabels(),*a.get_yticklabels()]
  for tx in texts:
   if not tx.get_visible() or not tx.get_text():continue
   # Offscreen ticks are not drawn by the axes renderer.
   if tx in a.get_xticklabels() and not a.get_xlim()[0]-1e-7<=tx.get_position()[0]<=a.get_xlim()[1]+1e-7:continue
   if tx in a.get_yticklabels() and not a.get_ylim()[0]-1e-7<=tx.get_position()[1]<=a.get_ylim()[1]+1e-7:continue
   bb=tx.get_window_extent(ren)
   assert figbox.x0-1<=bb.x0 and bb.x1<=figbox.x1+1 and figbox.y0-1<=bb.y0 and bb.y1<=figbox.y1+1,(tx.get_text(),bb)
   assert not lg.overlaps(bb),(tx.get_text(),'legend overlaps')
 for suffix in ('pdf','png'):
  meta={'CreationDate':None,'Title':'CIFAR-10 original and v6 accuracy' if stem=='fig_old_vs_new' else 'Accuracy gaps by training seed and model'} if suffix=='pdf' else {}
  fig.savefig(out/(stem+'.'+suffix),dpi=320,metadata=meta)
 print(stem,H,'vector + png saved')
src.save=callback
out.mkdir(parents=True,exist_ok=False)
src.figures(out,data,authors)