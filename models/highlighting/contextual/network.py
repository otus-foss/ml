"""Adapt the upper half of compact E5 and bind each request to its message."""

from shared import *
from windows import BINS
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

WIDTH=384
HIDDEN=128
HEADS=4


class Context(nn.Module):
    def __init__(self,layers):
        super().__init__()
        self.layers=layers
        self.slot=nn.Parameter(torch.randn(BINS,WIDTH)*.03)
        self.project=nn.Sequential(nn.Linear(WIDTH*BINS,HIDDEN),nn.LayerNorm(HIDDEN),nn.GELU(),nn.Dropout(.2))
        self.detect=nn.Linear(HIDDEN,1)
        self.order=nn.Sequential(nn.Linear(4,32),nn.Tanh())
        self.query=nn.Linear(HIDDEN+32,HIDDEN)
        self.key_value=nn.Linear(HIDDEN,2*HIDDEN)
        self.relative=nn.Embedding(17,HEADS)
        nn.init.zeros_(self.relative.weight)
        self.status=nn.Sequential(nn.Linear(HIDDEN*2+32,160),nn.LayerNorm(160),nn.GELU(),
                                  nn.Dropout(.2),nn.Linear(160,len(STATES)))

    def forward(self,x,mask,can_select):
        b,n=mask.shape
        attention=mask.repeat_interleave(BINS,1)[:,None,None,:]
        x=x+self.slot.repeat(n,1)
        for layer in self.layers:
            x=layer(x,attention)
        h=self.project(x.reshape(b,n,-1))
        detect=self.detect(h).squeeze(-1)
        # The first or last request can change independently of the others.
        # Infer order using predicted candidates only, including during training.
        p=detect.detach().sigmoid()*can_select
        before=p.cumsum(1)-p
        after=p.sum(1,keepdim=True)-before-p
        pos=torch.arange(n,device=h.device)
        rank=pos.expand(b,n)
        order=self.order(torch.stack([before,after,rank*.2,(mask.sum(1,keepdim=True)-1-rank)*.2],-1).clamp(0,3))
        q=self.query(torch.cat([h,order],-1))
        k,v=self.key_value(h).chunk(2,-1)
        def split(t):
            return t.reshape(b,n,HEADS,-1).transpose(1,2)
        distance=(pos[None,:]-pos[:,None]).clamp(-8,8)+8
        bias=self.relative(distance).permute(2,0,1)[None].masked_fill(~mask[:,None,None,:],-1e4)
        context=F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=bias)
        z=torch.cat([h,order,context.transpose(1,2).reshape(b,n,HIDDEN)],-1)
        return detect,self.status(z)


def batch_inputs(features,indices):
    lengths=torch.tensor([len(x)//BINS for x in features])
    mask=torch.arange(int(lengths.max()))[None]<lengths[:,None]
    candidates=torch.zeros_like(mask)
    for row,ids in enumerate(indices):
        candidates[row,ids]=True
    return pad_sequence(features,batch_first=True),mask,candidates


def initial():
    encoder=Encoder(ASSETS,4)
    return Context(encoder.net.layers[2:]).train()


def pack(net,out):
    # The compact checkpoint contains all four layers. Preserve the original prefix.
    tensors=load_file(ASSETS/"encoder4.safetensors")
    packed={"prefix."+k:t for k,t in tensors.items() if not k.startswith(("layers.2.","layers.3."))}
    for k,x in net.state_dict().items():
        if k.startswith("layers.") and x.ndim==2:
            scale=x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127
            packed["adapted."+k+".scale"]=scale
            x=(x/scale).round().clamp(-127,127).to(torch.int8)
        packed["adapted."+k]=x.contiguous()
    save_file(packed,out)


def unpack(path):
    from vendor.network import Model
    with torch.device("meta"):
        prefix=Model(10111,384,12,1536,2)
        prefix.classify=nn.Identity()
        top=Context(nn.ModuleList([Layer(384,12,1536) for _ in range(2)]))
    weights=load_file(path)
    for key in list(weights):
        if key.endswith(".scale"):
            name=key.removesuffix(".scale")
            weights[name]=weights[name].float()*weights.pop(key)
    for name,model in (("prefix.",prefix),("adapted.",top)):
        model.load_state_dict({k[len(name):]:v for k,v in weights.items() if k.startswith(name)},assign=True)
        model.eval()
    return prefix,top
