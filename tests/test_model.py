import os,sys,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
import numpy as np
from model import CharTokenizer,TinyTransformer,softmax
from corpus import CORPUS
class TestLLM(unittest.TestCase):
    def setUp(self): self.tok=CharTokenizer(CORPUS); self.data=self.tok.encode(CORPUS)
    def test_tokenizer_roundtrip(self): self.assertEqual(self.tok.decode(self.tok.encode("the cat")), "the cat")
    def test_bpe_lite_merges(self): self.assertTrue(len(self.tok.learn_bpe_lite(CORPUS,5))>=1)
    def test_softmax_sums_to_one(self): self.assertAlmostEqual(float(softmax(np.array([1.,2.,3.])).sum()),1.0,places=9)
    def test_forward_shape(self):
        m=TinyTransformer(self.tok.vocab_size); logits,_=m.forward(self.data[:10]); self.assertEqual(logits.shape,(10,self.tok.vocab_size))
    def test_causal_mask(self):
        # Changing a future token must not change earlier logits.
        m=TinyTransformer(self.tok.vocab_size); a=list(self.data[:8]); b=a.copy(); b[-1]=(b[-1]+1)%self.tok.vocab_size
        la,_=m.forward(a); lb,_=m.forward(b); np.testing.assert_allclose(la[:-1],lb[:-1],atol=1e-10)
    def test_gradient_check(self):
        m=TinyTransformer(9,d_model=8,hidden=12,max_len=16,seed=2); toks=[1,2,3,4]; tg=[2,3,4,5]
        _,g=m.loss_and_grads(toks,tg); eps=1e-6; idx=(0,0); old=m.params["Wout"][idx]
        m.params["Wout"][idx]=old+eps; lp,_=m.loss_and_grads(toks,tg)
        m.params["Wout"][idx]=old-eps; lm,_=m.loss_and_grads(toks,tg); m.params["Wout"][idx]=old
        self.assertAlmostEqual(float(g["Wout"][idx]),(lp-lm)/(2*eps),places=4)
    def test_training_reduces_loss(self):
        m=TinyTransformer(self.tok.vocab_size); h=m.train(self.data,steps=150,log_every=50); self.assertLess(h[-1][1],h[0][1])
    def test_generation_length(self):
        m=TinyTransformer(self.tok.vocab_size); out=m.generate(self.tok.encode("the "),n=12); self.assertEqual(len(out),16)
if __name__=="__main__": unittest.main()
