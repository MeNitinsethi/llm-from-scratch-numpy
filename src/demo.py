import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from model import CharTokenizer,TinyTransformer
from corpus import CORPUS

def ascii_plot(values):
    vals=[v for _,v in values]; lo,hi=min(vals),max(vals); span=(hi-lo) or 1
    return "\n".join(f"step {s:4d} loss {v:.4f} "+"#"*max(1,int((v-lo)/span*40)) for s,v in values)

def main(steps=500):
    tok=CharTokenizer(CORPUS); merges=tok.learn_bpe_lite(CORPUS,8)
    print(f"corpus chars={len(CORPUS)} vocab={tok.vocab_size}")
    print("BPE-lite merges:",[(a+b,c) for (a,b),c in merges])
    data=tok.encode(CORPUS); model=TinyTransformer(tok.vocab_size)
    print(f"parameters={model.parameter_count()}")
    hist=model.train(data,steps=steps,seq_len=32,lr=0.02,log_every=50)
    print(ascii_plot(hist)); print(f"loss {hist[0][1]:.4f} -> {hist[-1][1]:.4f}")
    print(f"perplexity={model.perplexity(data):.2f}")
    out=model.generate(tok.encode("the cat "),n=70,temperature=0.7,seed=5)
    print("generated:",repr(tok.decode(out)))
    return hist
if __name__=="__main__": main()
