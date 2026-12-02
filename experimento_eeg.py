"""Comparação descritiva de operadores por atraso em EEGdenoiseNet.
Não treina nem seleciona componentes usando EEG de referência.
"""
from pathlib import Path
import ast,csv,json,time,hashlib,platform,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'resultados';OUT.mkdir(exist_ok=True)
# Reutiliza exatamente as rotinas testadas no experimento harmônico anterior.
routine_path=ROOT/'rotinas_sobi_utilizadas.py'
source=(routine_path if routine_path.exists() else ROOT.parent/'github/pca-ica-geometric-equivalence/experiment_sobi.py').read_text(encoding='utf-8')
tree=ast.parse(source)
funcs=[ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['spectral','off','sobi']]
exec('\n\n'.join(funcs))
(ROOT/'rotinas_sobi_utilizadas.py').write_text('import numpy as np\n\n'+'\n\n'.join(funcs),encoding='utf-8')

def normed(a):
 a=np.asarray(a,dtype=float);a=a-a.mean();return a/np.sqrt(np.mean(a*a))

def embed(a,L):return np.lib.stride_tricks.sliding_window_view(a,L)[:,::-1].T.copy()

def operators(x,L,r):
 Y=embed(x,L);K=Y.shape[1];C0=Y@Y.T/K
 ev,U=np.linalg.eigh(C0);ind=np.argsort(ev)[::-1];ev=ev[ind];U=U[:,ind]
 if ev[-1]<=0:raise ValueError('Covariância não positiva: não regularizar silenciosamente')
 S,W=spectral(C0);P=U[:,:r]@U[:,:r].T
 # Autovalores não nulos coincidem na matriz dual; os demais K-L são zero.
 tail=(np.sum(ev)-np.cumsum(ev[:r]))/(K-np.arange(1,r+1))
 tilde=ev[:r]-tail
 if np.any(tilde<=0):raise ValueError('Autovalor NR retido não positivo')
 V=Y.T@U[:,:r]/np.sqrt(K*ev[:r])
 H=(Y@V)/np.sqrt(K*tilde);Scores=np.sqrt(K*tilde)[:,None]*V.T
 paired=H@Scores
 assert np.linalg.norm(paired-P@Y)/np.linalg.norm(Y)<1e-10
 G=(U[:,:r]*np.sqrt(tilde/ev[:r]))@U[:,:r].T
 Cs=[]
 for lag in [L,L+1]:
  R=Y[:,lag:]@Y[:,:-lag].T/(K-lag);R=(R+R.T)/2;Cs.append(W@R@W)
 start=time.perf_counter();Q,loss,sweeps=sobi(Cs,max_sweeps=50,tol=1e-12);elapsed=time.perf_counter()-start
 idx=np.argsort(np.diag(Q@Cs[0]@Q.T))[-r:]
 PS=Q[idx,:].T@Q[idx,:];A=S@PS@W
 assert np.linalg.norm(S@Q.T@Q@W-np.eye(L),'fro')<1e-7
 return {'PCA_NR_pareada':P,'NR_direcoes_unitarias':G,'SOBI_grupos':A},dict(cond=float(ev[0]/ev[-1]),loss=loss,sweeps=sweeps,seconds=elapsed,paired_relative_error=float(np.linalg.norm(paired-P@Y)/np.linalg.norm(Y)))

def run():
 seed=20261129;rng=np.random.default_rng(seed);eeg=np.load(ROOT/'dados/EEG_all_epochs.npy',allow_pickle=False);eog=np.load(ROOT/'dados/EOG_all_epochs.npy',allow_pickle=False)
 ids=rng.choice(len(eeg),100,replace=False);artids=rng.choice(len(eog),100,replace=False)
 white=rng.normal(size=(100,512));np.savez_compressed(OUT/'indices_e_ruido.npz',eeg_indices=ids,eog_indices=artids,white=white)
 # Protocolo fechado antes da primeira execução: L=12,r=4, SNR=-5,0,5 dB.
 rows=[];example=None
 for L,count,snrs in [(12,100,[-5,0,5]),(8,30,[0]),(24,30,[0])]:
  r=4
  for j in range(count):
   s=normed(eeg[ids[j]])
   for noise_type,a in [('branco',white[j]),('ocular',eog[artids[j]])]:
    e=normed(a)
    for snr in snrs:
     n=10**(-snr/20)*e;x=s+n
     ops,info=operators(x,L,r);S=embed(s,L);N=embed(n,L);Y=S+N;ref=S[0]
     baseline=np.linalg.norm(N[0])/np.linalg.norm(ref)
     for name,A in ops.items():
      y=(A@Y)[0];signal=(A@S)[0];noise=(A@N)[0]
      rrmse=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));delta=float(np.linalg.norm(A-ops['PCA_NR_pareada'],'fro')/np.sqrt(r))
      # Inégalité determinística na janela: nenhuma hipótese harmônica.
      lhs=np.linalg.norm((A-ops['PCA_NR_pareada'])@Y,'fro');rhs=np.linalg.norm(A-ops['PCA_NR_pareada'],'fro')*np.linalg.norm(Y,2)
      assert lhs<=rhs+1e-8
      rows.append(dict(L=L,r=r,segment=j,eeg_id=int(ids[j]),eog_id=int(artids[j]),noise=noise_type,SNR_dB=snr,method=name,operator_distance=delta,RRMSE=rrmse,RRMSE_input=float(baseline),signal_distortion=float(np.linalg.norm(signal-ref)/np.linalg.norm(ref)),noise_fraction=float(np.linalg.norm(noise)/np.linalg.norm(N[0])),correlation=float(np.corrcoef(y,ref)[0,1]),**info))
     if L==12 and j==0 and noise_type=='ocular' and snr==0:
      example={'reference':ref,'input':Y[0],**{name:(A@Y)[0] for name,A in ops.items()}}
   if j%25==0:print('L',L,'segmento',j,flush=True)
 with (OUT/'resultados_individuais.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary=[]
 for L,count,snrs in [(12,100,[-5,0,5]),(8,30,[0]),(24,30,[0])]:
  for noise_type in ['branco','ocular']:
   for snr in snrs:
    for name in ['PCA_NR_pareada','NR_direcoes_unitarias','SOBI_grupos']:
     sub=[z for z in rows if z['L']==L and z['noise']==noise_type and z['SNR_dB']==snr and z['method']==name]
     record=dict(L=L,noise=noise_type,SNR_dB=snr,method=name,n=len(sub))
     for key in ['operator_distance','RRMSE','RRMSE_input','signal_distortion','noise_fraction','correlation','cond','loss','sweeps','seconds','paired_relative_error']:
      v=np.array([z[key] for z in sub]);record[key+'_median']=float(np.median(v));record[key+'_mean']=float(v.mean());record[key+'_q25']=float(np.quantile(v,.25));record[key+'_q75']=float(np.quantile(v,.75))
     record['fraction_better_than_input']=float(np.mean([z['RRMSE']<z['RRMSE_input'] for z in sub]));summary.append(record)
 data={'seed':seed,'unit':'segmentos, não participantes independentes','primary_L':12,'rank':4,'N_primary':100,'sensitivity_N':30,'SNR_convention':'10 log10(mean(s^2)/mean(n^2)); amplitude=10^(-SNR/20)','selection':'r maiores diagonais no atraso L; sem referência limpa','JD_max_sweeps':50,'JD_tolerance':1e-12,'sampling_Hz':256,'runtime':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},'summary':summary,'max_paired_relative_error':max(z['paired_relative_error'] for z in rows)}
 (OUT/'resumo.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 colors=['#245b88','#bd6a32','#25836d'];labels=['PCA / NR pareada','NR com direções unitárias','SOBI com grupos']
 for ax,noise_type in zip(axs,['branco','ocular']):
  for name,color,label in zip(['PCA_NR_pareada','NR_direcoes_unitarias','SOBI_grupos'],colors,labels):
   sub=[z for z in summary if z['L']==12 and z['noise']==noise_type and z['method']==name]
   ax.plot([z['SNR_dB'] for z in sub],[z['RRMSE_median'] for z in sub],marker='o',label=label,color=color)
  ax.plot([-5,0,5],10**(-np.array([-5,0,5])/20),':',color='gray',label='Entrada nominal');ax.set(xlabel='SNR de entrada (dB)',ylabel='Mediana do erro relativo',title='Ruído branco' if noise_type=='branco' else 'Artefato ocular');ax.grid(alpha=.15)
 axs[0].legend(fontsize=7);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figura9_eeg_erros.{ext}',dpi=450)
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,3.6));t=np.arange(11,512)/256
 ax.plot(t,example['input'],color='#bbbbbb',lw=.8,label='Mistura ocular 0 dB');ax.plot(t,example['reference'],color='black',lw=1.1,label='Referência do benchmark')
 for name,color,label in zip(['PCA_NR_pareada','SOBI_grupos'],[colors[0],colors[2]],[labels[0],labels[2]]):ax.plot(t,example[name],color=color,lw=.9,label=label)
 ax.set(xlabel='Tempo (s)',ylabel='Amplitude normalizada',title='Primeiro segmento sorteado, sem escolha visual');ax.legend(fontsize=8,ncol=2);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figura10_eeg_exemplo.{ext}',dpi=450)
 plt.close(fig)
 print(json.dumps({'max_paired_relative_error':data['max_paired_relative_error'],'zero_dB':[s for s in summary if s['L']==12 and s['SNR_dB']==0]},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
