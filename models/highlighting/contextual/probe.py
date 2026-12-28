from shared import *
import time
torch.set_num_interop_threads(1)
torch.manual_seed(SEED)
torch.set_num_threads(3)
net=Encoder(ASSETS,4).net
layers=net.layers[2:].train()
opt=torch.optim.AdamW(layers.parameters(),lr=5e-5)
for shape in ((6,320),(16,56)):
    b,t=shape
    x=torch.randn(b,t,384)
    mask=torch.ones(b,1,1,t,dtype=torch.bool)
    for threads in (3,6,10):
        torch.set_num_threads(threads)
        for i in range(7):
            if i==1:
                start=time.monotonic()
            opt.zero_grad(set_to_none=True)
            y=x
            for layer in layers:
                y=layer(y,mask)
            y[:,:,0].mean().backward()
            opt.step()
        elapsed=time.monotonic()-start
        print(shape,threads,elapsed,6*b*t/elapsed,"piece/s",flush=True)
