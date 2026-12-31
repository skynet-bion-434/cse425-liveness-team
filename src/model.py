import torch.nn as nn
def build_net(arch='ref'):
    L=[];c=3
    if arch=='ref':
        for o in(16,32,64): L+=[nn.Conv2d(c,o,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)];c=o
        return nn.Sequential(*L,nn.Flatten(),nn.Linear(64*14*14,1))
    for o in(32,64,128,256):
        L+=[nn.Conv2d(c,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2)];c=o
    return nn.Sequential(*L,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(256,1))
def n_params(net): return sum(p.numel() for p in net.parameters() if p.requires_grad)
def breakdown(net):
    c=sum(p.numel() for m in net if isinstance(m,nn.Conv2d) for p in m.parameters())
    w=sum(m.weight.numel() for m in net if isinstance(m,nn.Linear)); b=sum(m.bias.numel() for m in net if isinstance(m,nn.Linear))
    return dict(conv=c,w=w,b=b,other=n_params(net)-c-w-b)
def table(net):
    L=[f'{type(m).__name__:<18}{sum(p.numel() for p in m.parameters()):>9}' for m in net]
    return '\n'.join(L+[f'total             {n_params(net):>9}',str(breakdown(net))])

