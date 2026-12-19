from __future__ import annotations
import argparse, hashlib, json, os, random, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, IterableDataset
import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, roc_auc_score
sys.path.insert(0, ".")
from configs.lab3_config import Lab3Config

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()                

def seed_everything(seed, deterministic=True): # фиксируем все сиды
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)  
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)  # CUDA-сиды
    if deterministic: 
        torch.use_deterministic_algorithms(True, warn_only=True) # детерминированные операции
        if hasattr(torch.backends, "cudnn"): # если есть cuDNN
            torch.backends.cudnn.deterministic=True # детерминизм cuDNN
            torch.backends.cudnn.benchmark=False # отключаем бенчмарк
def read_labels(path, chunksize): # читаем классы чанками
    labels=[] # список меток
    for frame in pd.read_csv(path, header=None, na_values="?", chunksize=chunksize):  # чанками
        labels.extend(pd.to_numeric(frame.iloc[:,-1], errors="coerce").fillna(1).astype(int).tolist())  # последний столбец в int
    y=np.asarray(labels)  # в numpy-массив
    if not np.isin(y, np.arange(1,17)).all():  
        raise ValueError("Последний столбец должен содержать классы Arrhythmia 1..16")
    return (y != 1).astype(np.int64)         # 1 = норма, всё остальное = аномалия

def split_indices(y, cfg): # стратифицированное разбиение индексов
    idx=np.arange(len(y)) # все индексы
    trainval, test=train_test_split(idx,test_size=cfg.test_size,random_state=cfg.random_seed,stratify=y) # train+val/test
    train, val=train_test_split(trainval,test_size=cfg.validation_size,random_state=cfg.random_seed,stratify=y[trainval])  # train/val
    return np.sort(train), np.sort(val), np.sort(test) # возвращаем отсортированные индексы

def iter_frames(path, chunksize): # генератор чанков признаков
    offset=0 # смещение по строкам
    for frame in pd.read_csv(path,header=None,na_values="?",chunksize=chunksize): # читаем чанк
        n=len(frame); X=frame.iloc[:,:-1].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=np.float32) # все столбцы кроме последнего d float32
        X[~np.isfinite(X)]=np.nan # нечисловые d NaN
        yield offset, X # отдаем смещение, матрица
        offset += n # сдвигаем смещение

def fit_preprocessor(path, train_normal_idx, cfg): # фит медиану/среднее/масштаб на train_normal
    cols=[[] for _ in range(279)] # список списков значений по столбцам
    selected=set(train_normal_idx.tolist())  # индексы нормальных train-объектов
    for offset,X in iter_frames(path,cfg.chunk_size):  # идём по чанкам
        local=sorted(i-offset for i in selected if offset <= i < offset+len(X))  # локальные индексы в чанке
        if local: # если в чанке есть нужные строки
            block=X[local] # выбираем их
            for j in range(X.shape[1]): # по каждому столбцу
                vals=block[:,j]; vals=vals[np.isfinite(vals)]  # только конечные значения
                if len(vals): cols[j].append(vals)  # копим
    med=np.array([np.median(np.concatenate(c)) if c else 0.0 for c in cols],dtype=np.float32)  # медиана по столбцу
    sums=np.zeros(len(med),dtype=np.float64); sums2=np.zeros(len(med),dtype=np.float64); count=0  # аккумуляторы
    for offset,X in iter_frames(path,cfg.chunk_size):  # второй проход - для mean/std
        local=sorted(i-offset for i in selected if offset <= i < offset+len(X))
        if not local: continue
        block=np.where(np.isfinite(X[local]),X[local],med).astype(np.float64)  # NaN в медиана
        sums += block.sum(0); sums2 += (block**2).sum(0); count += len(block)  # суммы и суммы квадратов
    mean=(sums/max(count,1)).astype(np.float32)  # среднее
    var=np.maximum(sums2/max(count,1)-mean.astype(np.float64)**2,1e-8) # дисперсия
    scale=np.sqrt(var).astype(np.float32) # std
    return med,mean,scale # возвращаем статистики

def transform(X, stats, clip=10.0):
    med, mean, scale = stats
    X = np.where(np.isfinite(X), X, med)
    Z = (X - mean) / scale
    return np.clip(Z, -clip, clip).astype(np.float32)

def load_selected(path, indices, cfg, stats):
    selected=set(indices.tolist()); pieces=[]
    for offset,X in iter_frames(path,cfg.chunk_size):
        local=sorted(i-offset for i in selected if offset <= i < offset+len(X))
        if local: pieces.append(transform(X[local],stats))
    return np.concatenate(pieces,axis=0) if pieces else np.empty((0,len(stats[0])),np.float32)

class ChunkStream(IterableDataset):
    def __init__(self,path,indices,cfg,stats):
        self.path=str(path); self.indices=np.asarray(indices); self.cfg=cfg; self.stats=stats; self.epoch=0
    def set_epoch(self,epoch): self.epoch=epoch
    def __iter__(self):
        rng=np.random.RandomState(self.cfg.random_seed+self.epoch)
        order=rng.permutation(self.indices)
        selected=set(order.tolist())
        for offset,X in iter_frames(self.path,self.cfg.chunk_size):
            local=sorted(i-offset for i in selected if offset <= i < offset+len(X))
            if local:
                block=transform(X[local],self.stats)
                for row in block: yield torch.from_numpy(row.copy())

class ArrayDataset(Dataset):
    def __init__(self,X): self.X=torch.from_numpy(X)
    def __len__(self): return len(self.X)
    def __getitem__(self,i): return self.X[i]

class Autoencoder(nn.Module):
    def __init__(self,n_features,hidden,latent):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n_features,hidden),nn.ReLU(),nn.Linear(hidden,latent))
        self.decoder=nn.Sequential(nn.Linear(latent,hidden),nn.ReLU(),nn.Linear(hidden,n_features))
    def forward(self,x): return self.decoder(self.encoder(x))

def choose_device(cfg):
    if cfg.device=="cpu": return torch.device("cpu")
    if cfg.device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("Запрошен CUDA, но CUDA недоступна")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one(mode,cfg,train_idx,val_idx,test_idx,y,stats,device):
    train_normal=train_idx[y[train_idx]==0]
    val_normal=val_idx[y[val_idx]==0]
    proc=psutil.Process(os.getpid()); base=proc.memory_info().rss/(1024**2); peak=base
    Xval=load_selected(cfg.data_path,val_normal,cfg,stats)
    Xtest=load_selected(cfg.data_path,test_idx,cfg,stats)
    peak=max(peak,proc.memory_info().rss/(1024**2))
    ytest=y[test_idx]
    model=Autoencoder(len(stats[0]),cfg.hidden_dim,cfg.latent_dim).to(device)
    params=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.learning_rate)
    loss_fn=nn.MSELoss()
    if mode=="full":
        Xtrain=load_selected(cfg.data_path,train_normal,cfg,stats)
        peak=max(peak,proc.memory_info().rss/(1024**2))
        loader=DataLoader(ArrayDataset(Xtrain),batch_size=cfg.batch_size,shuffle=True,generator=torch.Generator().manual_seed(cfg.random_seed))
    else:
        stream=ChunkStream(cfg.data_path,train_normal,cfg,stats)
        loader=DataLoader(stream,batch_size=cfg.batch_size,num_workers=0)
    best=float("inf"); best_state=None; wait=0; history=[]
    start=time.perf_counter()
    for epoch in range(cfg.epochs):
        if mode=="chunk": stream.set_epoch(epoch)
        model.train(); losses=[]
        for batch in loader:
            batch=batch.to(device); optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(batch),batch); loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
            peak=max(peak,proc.memory_info().rss/(1024**2))
        model.eval()
        with torch.no_grad():
            val=torch.from_numpy(Xval).to(device)
            val_loss=float(loss_fn(model(val),val).cpu())
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"val_loss":val_loss})
        if val_loss < best-cfg.min_delta:
            best=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=cfg.patience: break
    elapsed=time.perf_counter()-start
    model.load_state_dict(best_state); model.to(device); model.eval()
    def errors(arr):
        out=[]
        with torch.no_grad():
            for i in range(0,len(arr),cfg.batch_size):
                x=torch.from_numpy(arr[i:i+cfg.batch_size]).to(device)
                out.extend(((model(x)-x)**2).mean(1).cpu().numpy().tolist())
        return np.asarray(out)
    val_err=errors(Xval); threshold=float(np.quantile(val_err,cfg.threshold_quantile))
    scores=errors(Xtest); pred=(scores>threshold).astype(int)
    model_cpu=model.to("cpu").eval()
    with torch.no_grad():
        cpu_x=torch.from_numpy(Xtest[:min(len(Xtest),cfg.batch_size)])
        cpu_pred=model_cpu(cpu_x).numpy()
    if device.type == "cuda":
        model_cuda=model_cpu.to(device).eval()
        with torch.no_grad():
            gpu_pred=model_cuda(cpu_x.to(device)).cpu().numpy()
        parity_max_abs=float(np.max(np.abs(cpu_pred-gpu_pred)))
    else:
        parity_max_abs=0.0
    model=model_cpu.to(device)
    metrics=calculate_metrics(ytest,scores,pred,cfg)
    metrics["cpu_device_max_abs_diff"]=parity_max_abs
    metrics["cpu_device_parity_pass"]=bool(parity_max_abs <= 1e-5)
    metrics.update({"mode":mode,"epochs_ran":len(history),"best_val_loss":best,"threshold":threshold,
                    "train_time_sec":elapsed,"peak_rss_delta_mb":max(0,peak-base),"n_parameters":params,
                    "n_train_normal":len(train_normal),"n_test":len(ytest)})
    return model,metrics,history,scores,pred,ytest

def calculate_metrics(y,scores,pred,cfg):
    def p_at_k():
        k=min(cfg.precision_k,len(y))
        return float(y[np.argsort(scores,kind="mergesort")[-k:]].mean()) if k else float("nan")
    return {"pr_auc":float(average_precision_score(y,scores)),
            "roc_auc":float(roc_auc_score(y,scores)) if len(np.unique(y))==2 else float("nan"),
            "precision_at_k":p_at_k(),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0))}

def bootstrap(y,scores,pred,cfg):
    rng=np.random.RandomState(cfg.bootstrap_seed); vals={k:[] for k in ["pr_auc","roc_auc","precision_at_k","precision","recall","f1"]}
    for _ in range(cfg.bootstrap_samples):
        ix=rng.randint(0,len(y),len(y)); yy=y[ix]; ss=scores[ix]; pp=pred[ix]
        m=calculate_metrics(yy,ss,pp,cfg)
        for k,v in m.items():
            if np.isfinite(v): vals[k].append(v)
    out={}
    for k,v in vals.items():
        lo,hi=np.percentile(v,[2.5,97.5]) if v else (np.nan,np.nan)
        out[k+"_lower"]=float(lo); out[k+"_upper"]=float(hi)
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full","chunk","both"],default=None)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default=None)
    args=parser.parse_args()
    cfg=Lab3Config()
    if args.device: cfg.device=args.device
    mode_arg=args.mode or cfg.loading_mode
    if not cfg.data_path.exists(): raise FileNotFoundError(f"Датасет не найден: {cfg.data_path}. Поместите arrhythmia.data в data/raw/")
    cfg.output_dir.mkdir(parents=True,exist_ok=True)
    seed_everything(cfg.random_seed,cfg.deterministic)
    y=read_labels(cfg.data_path,cfg.chunk_size)
    train_idx,val_idx,test_idx=split_indices(y,cfg)
    train_normal=train_idx[y[train_idx]==0]
    stats=fit_preprocessor(cfg.data_path,train_normal,cfg)
    device=choose_device(cfg)
    modes=["full","chunk"] if mode_arg=="both" else [mode_arg]
    all_rows=[]; all_hist={}
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri); mlflow.set_experiment(cfg.experiment_name)
    for mode in modes:
        seed_everything(cfg.random_seed,cfg.deterministic)
        with mlflow.start_run(run_name=f"autoencoder_{mode}") as run:
            model,metrics,history,scores,pred,yt=train_one(mode,cfg,train_idx,val_idx,test_idx,y,stats,device)
            # Повтор с тем же зерном: проверяем объявленный допуск 0.005.
            seed_everything(cfg.random_seed,cfg.deterministic)
            _,repeat_metrics,_,repeat_scores,_,_=train_one(mode,cfg,train_idx,val_idx,test_idx,y,stats,device)
            repeat_delta=float(np.max(np.abs(scores-repeat_scores))) if len(scores) else 0.0
            metrics["repeat_max_score_diff"]=repeat_delta
            metrics["repeat_pass"]=bool(repeat_delta <= 0.005)
            if not metrics["repeat_pass"]:
                raise RuntimeError(f"Повтор обучения не прошёл допуск 0.005: {repeat_delta}")
            metrics.update(bootstrap(yt,scores,pred,cfg))
            metrics["mlflow_run_id"]=run.info.run_id
            metrics["data_sha256"]=sha256(cfg.data_path)
            model_path=cfg.output_dir/f"dl_model_{mode}.pt"
            torch.save({"state_dict":model.cpu().state_dict(),"n_features":len(stats[0]),"hidden_dim":cfg.hidden_dim,
                        "latent_dim":cfg.latent_dim,"median":stats[0],"mean":stats[1],"scale":stats[2],
                        "threshold":metrics["threshold"],"config":cfg.model_dump()},model_path)
            metrics["model_sha256"]=sha256(model_path)
            all_rows.append(metrics); all_hist[mode]=history
            mlflow.log_params({k:str(v) for k,v in cfg.model_dump().items() if k not in {"output_dir"}})
            mlflow.log_param("architecture","MLP autoencoder 279-64-32-64-279")
            mlflow.log_param("mode",mode); mlflow.log_param("device",str(device))
            mlflow.log_metrics({k:float(v) for k,v in metrics.items() if isinstance(v,(int,float)) and np.isfinite(v)})
            mlflow.log_artifact(str(model_path))
            mlflow.log_dict(metrics, "metrics.json")
            mlflow.log_dict(history, "loss_history.json")
    pd.DataFrame(all_rows).to_csv(cfg.output_dir/"dl_metrics.csv",index=False)
    with open(cfg.output_dir/"loss_history.json","w") as f: json.dump(all_hist,f,indent=2)
    plt.figure(figsize=(8,5))
    for mode,hist in all_hist.items():
        plt.plot([x["epoch"] for x in hist],[x["train_loss"] for x in hist],label=f"{mode} train")
        plt.plot([x["epoch"] for x in hist],[x["val_loss"] for x in hist],linestyle="--",label=f"{mode} validation")
    plt.xlabel("Эпоха"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
    plt.savefig(cfg.output_dir/"loss_curves.png",dpi=150); plt.close()
    if len(all_rows)==2:
        pd.DataFrame([{"mode":r["mode"],"peak_rss_delta_mb":r["peak_rss_delta_mb"],"train_time_sec":r["train_time_sec"]} for r in all_rows]).to_csv(cfg.output_dir/"memory_compare.csv",index=False)
    pd.DataFrame([{"mode":r["mode"],"cpu_device_max_abs_diff":r["cpu_device_max_abs_diff"],
                   "tolerance":1e-5,"pass":r["cpu_device_parity_pass"]} for r in all_rows]).to_csv(cfg.output_dir/"device_parity.csv",index=False)
    if (cfg.output_dir/"dl_model_full.pt").exists():
        import shutil
        shutil.copy2(cfg.output_dir/"dl_model_full.pt",cfg.output_dir/"dl_model.pt")
    print(pd.DataFrame(all_rows).to_string(index=False))
    print(f"device={device}; параметры={sum(p.numel() for p in model.parameters())}")

if __name__=="__main__": main()
