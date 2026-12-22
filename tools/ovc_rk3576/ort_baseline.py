from pathlib import Path
import sys
import numpy as np, onnxruntime as ort, time, struct, json
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
def read_wav(path):
 b=path.read_bytes()
 pos=12
 while pos+8<=len(b):
  tag,n=struct.unpack_from("<4sI",b,pos)
  d=b[pos+8:pos+8+n];pos+=8+n+(n&1)
  if tag==b"fmt ":
   form,nch,sr,_,_,bits=struct.unpack_from("<HHIIHH",d)
  elif tag==b"data":
   if form==3 and bits==32:x=np.frombuffer(d,"<f4")
   elif form==1 and bits==16:x=np.frombuffer(d,"<i2").astype(np.float32)/32768
   else:raise ValueError((form,bits))
   assert nch==1
   return sr,x.copy()
 raise ValueError(path)
def metrics(a,b):
 diff=a.astype(np.float64)-b.astype(np.float64)
 return dict(max_abs=float(np.max(np.abs(diff))),rms=float(np.sqrt(np.mean(diff**2))),rel_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(b),1e-20)))
def session(path):
 opts=ort.SessionOptions()
 opts.intra_op_num_threads=4
 opts.inter_op_num_threads=1
 opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
 return ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
sr,ref=read_wav(root/"example_0010/reference.wav")
sr2,mix=read_wav(root/"example_0010/input.wav")
_,ref_wav=read_wav(root/"example_0010/onnx.wav")
_,pyt_wav=read_wav(root/"example_0010/pytorch.wav")
assert sr==sr2==16000 and len(mix)==len(ref_wav)==len(pyt_wav)
print("audio",sr,"ref",len(ref),"mix",len(mix),"peak",float(np.max(np.abs(mix))))
enr=session(root/"enrollment.onnx");sep=session(root/"separator_320ms.onnx")
ts=[]
for i in range(4):
 t=time.perf_counter()
 key,val=enr.run(None,{"reference":ref[None,:]})
 ts.append((time.perf_counter()-t)*1000)
print("enrollment",key.shape,val.shape,"ms",ts,"range",float(key.min()),float(key.max()))
initial=dict(np.load(root/"initial_state.npz"))
print("initial",[(k,v.shape,str(v.dtype)) for k,v in list(initial.items())[:3]])
np.savez(out/"enrollment-ref.npz",reference=ref[None,:],key=key,value=val)
state={k:v.copy() for k,v in initial.items()}
names=[o.name for o in sep.get_outputs()]
times=[];wave=[]
for i,start in enumerate(range(0,len(mix),5120)):
 chunk=mix[start:start+5120][None,:]
 feed={"mixture":chunk,"key":key,"value":val,**state}
 t=time.perf_counter(); vals=sep.run(None,feed);times.append((time.perf_counter()-t)*1000)
 nexts=dict(zip(names,vals));wave.append(vals[0].ravel())
 if i in (0,1,21):
  np.savez(out/f"chunk{i:02d}_in.npz",**feed)
  np.savez(out/f"chunk{i:02d}_ref.npz",**nexts)
 state={name.replace("next_","state_",1):v for name,v in nexts.items() if name.startswith("next_")}
print("separator chunks",len(times),"median_ms",np.median(times),"mean_ms",np.mean(times),"final_chunk",len(wave[-1]))
wave=np.concatenate(wave)
print("reference exported onnx.wav",metrics(wave,ref_wav),"pytorch.wav",metrics(wave,pyt_wav))
np.save(out/"ort_output.npy",wave)
np.savez(out/"ort_final_state.npz",**state)
np.savez(out/"audio.npz",reference=ref[None,:],mixture=mix[None,:],onnx=ref_wav,pytorch=pyt_wav)
(out/"baseline.json").write_text(json.dumps(dict(ref_samples=len(ref),mix_samples=len(mix),key_shape=list(key.shape),enroll_ms=ts,sep_ms=times,onnx_error=metrics(wave,ref_wav),pytorch_error=metrics(wave,pyt_wav)),indent=2))
