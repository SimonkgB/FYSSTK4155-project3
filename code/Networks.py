import torch
from torch import nn
from typing import cast

from config import N_CLASSES
from transforms import Standardize, AvgPoolFlatten
from GravitySpyLoader import class_weights








ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


def make_activation(name: str, **kwargs): # feed as many at a time as you want, i hope :|
    return ACTIVATIONS[name](**kwargs)

import numpy as np
class LogisticRegressionNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int=N_CLASSES):
        super().__init__()
        self.flatten = nn.Flatten()
        # z = x W^T + b with W (n_classes, n_features), b (n_classes,)
        self.linear = nn.Linear(n_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #print(self.flatten(x).shape)
        return self.linear(self.flatten(x))   # (B, n_classes) logits


class FFNN(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...],
                 activation: str, n_classes: int):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = n_features
        for h in hidden:
            layers.append(nn.Linear(in_dim, h))
            layers.append(make_activation(activation))
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))     # output logits no activation
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.flatten(x))




# separate outh the Conv. part of the CNN
class ConvBlock(nn.Module):
    """..."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
        activation: str = "relu", batch_norm: bool = True, pool: int = 2):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2,
                                bias=not batch_norm)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(make_activation(activation))
        layers.append(nn.MaxPool2d(pool))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNN(nn.Module):
    """CNN for (B, C, 140, 170) input. in_channels=1: one view;
    in_channels=4: the views stacked as channels (early fusion)."""

    def __init__(self, in_channels: int = 1, channels: tuple[int, ...] = (16, 32, 64),
activation: str = "relu", dropout: float = 0.3, n_classes: int = N_CLASSES):
        super().__init__()
        blocks = []
        in_ch = in_channels
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, activation=activation))
            in_ch = out_ch
        self.conv = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.out_dim = channels[-1]
        self.head: nn.Module = nn.Sequential(nn.Dropout(dropout),
                                             nn.Linear(self.out_dim, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gap(self.conv(x))
        x = torch.flatten(x, 1)
        return self.head(x)




# plan for tmrw
# create a class for running multiple CNN in parallel one for each 4 time windows
# we argue that doing so will create a better model, but we are not perfectly sure, but it should be somewhat simple
# when this is done, we also need to verify the results by testing both softvoting and
# stacking, im more favorabe to stacking, but we do both cuz lelz




class MultiViewCNN(nn.Module):
    """Parallel branches, one CNN feature per window"""
    def __init__(self, n_views: int = 4, channels: tuple[int, ...] = (16, 32, 64),
                activation: str = "relu", dropout: float = 0.3, n_classes: int = N_CLASSES):
        super().__init__()
        self.n_views = n_views
        branches = []
        for _ in range(n_views):
            b = CNN(in_channels=1, channels=channels, activation=activation)
            b.head = nn.Identity()
            branches.append(b)
        self.branches = nn.ModuleList(branches)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_views * channels[-1], n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for v in range(self.n_views):
            branch = cast(CNN, self.branches[v])
            feats.append(branch(x[:, v:v + 1]))
        z = torch.cat(feats, dim=1)
        return self.head(z)


class SoftVotingCNN(nn.Module):
    def __init__(self, n_views:int = 4, n_classes: int = N_CLASSES):
        
        super().__init__()
 
        self.n_views = n_views 
        self.branches = nn.ModuleList([CNN(in_channels=1,n_classes=n_classes) for _ in range(n_views)])

        def forward(self,x):

            logits = [ cnn(x[:,v:v+1]) for v,cnn in enumerate(self.branches) ]

            return torch.stack(logits,dim=1)

        def predict_prob(self,x):

            logits          = self(x)
            probabilities   = torch.softmax(logits,dim=-1)

            return probabilities.mean(dim=1)
        

    

# next add 4 view softvoting?




def skibedi():
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import balanced_accuracy_score
    from code.config import Config, set_seed
    from code.GravitySpyLoader import GravitySpyData

    set_seed(2026)
    data = GravitySpyData(Config(views=("1.0",)))
    data.load()
    X_tr, y_tr = data.split("train")
    X_va, y_va = data.split("validation")

    # Standardise with training statistics
    # mean = X_tr.mean()
    # std = X_tr.std()
    # x_tr = torch.from_numpy((X_tr - mean) / std).flatten(1)
    # x_va = torch.from_numpy((X_va - mean) / std).flatten(1)
    X_tr_t = torch.from_numpy(X_tr)
    X_va_t = torch.from_numpy(X_va)
    standard = Standardize().fit(X_tr_t)   # statistics from TRAIN only
    pool_flat = AvgPoolFlatten(4)
    x_tr = pool_flat(standard(X_tr_t))
    x_va = pool_flat(standard(X_va_t))  # with k=4 torch.Size([5457, 1470]),,, ((35*42))
    print(x_tr.shape)

    t_tr = torch.from_numpy(y_tr)
    #print(y_tr)

    # class inballance
    # counts = np.bincount(y_tr)
    # print(counts)
    # print(len(counts))
    # print(len(y_tr))
    #w = torch.tensor(len(y_tr) / (N_CLASSES * counts), dtype=torch.float32) # the initial weights should allow for each to be eaqually probable and we must thus amplify the least numerous and downscale the most numeros  labels
    #print(w) moved this into its own func
    w = class_weights(y_tr, N_CLASSES)
    print(w)
    # must give dtype, otherwise it  loss_fn reads double and gets sad
    # print(w)

    model = LogisticRegressionNet(n_features=x_tr.shape[1])
    loss_fn = nn.CrossEntropyLoss(weight=w) # softmax plus nll, the loss is multipoed by the weight of each class so rare counts more.
    # ridge penelisation
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tr, t_tr), batch_size=64, shuffle=True)
    #print(loader)
    #print(model.parameters())
    for epoch in range(0, 31):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad() # reset the gradients, as torch axxumulates them
            loss = loss_fn(model(xb), yb)
            loss.backward() # run the backwards propegation and fill .grad for all params
            opt.step() # updates the params using the last lines gradients
            total += loss.item() * len(yb)
        if epoch % 5 == 0:
            model.eval() # must run this before validating
            with torch.no_grad():   # skipp tracking nthe gradients when evaluate, which uses less memory
                pred = model(x_va).argmax(dim=1).numpy()
            acc = (pred == y_va).mean()
            bacc = balanced_accuracy_score(y_va, pred)  # the mean of the accuracies so certain classes (liek blimp) dont dominate
            print(f"epoch {epoch}: train loss {total / len(y_tr)}, val acc {acc} val balanced acc {bacc}\n")

    param_sum = 0
    for p in model.parameters():
        param_sum+= p.numel()

    print(f"parameters: ",param_sum)
    return model


def på_skibedi_multi():
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import balanced_accuracy_score
    from code.config import Config, set_seed, DURATIONS
    from code.GravitySpyLoader import GravitySpyData

    set_seed(2026)
    data = GravitySpyData(Config(views=DURATIONS))      # all 4 windows: (N, 4, 140, 170)
    data.load()
    X_tr, y_tr = data.split("train")
    X_va, y_va = data.split("validation")

    X_tr_t = torch.from_numpy(X_tr)
    X_va_t = torch.from_numpy(X_va)
    standard = Standardize().fit(X_tr_t)                # one mean/std per view, from train only
    x_tr = standard(X_tr_t)
    x_va = standard(X_va_t)
    t_tr = torch.from_numpy(y_tr)

    counts = np.bincount(y_tr)
    w = torch.tensor(len(y_tr) / (N_CLASSES * counts), dtype=torch.float32)

    model = MultiViewCNN(n_views=4, channels=(16, 32, 64))

    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tr, t_tr), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_va), batch_size=256)

    for epoch in range(0, 15):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        model.eval()
        with torch.no_grad():
            uahhh = []
            for (xb,) in val_loader:
                uahhh.append(model(xb).argmax(dim=1))
            pred = torch.cat(uahhh).numpy()
        acc = (pred == y_va).mean()
        bacc = balanced_accuracy_score(y_va, pred)
        print(f"epoch {epoch}: train loss {total / len(y_tr)}, val acc {acc}, val balanced acc {bacc}\n")
    return model

# next we have to add the late fusion ensambles to actually test this full thingy





# simple test to see if all activations are created and applied correclty, should print (input(ie. 8), 22)
def shapes():
    x_flat = torch.randn(8, 1470)
    x2_flat = torch.randn(8,1,140,170)
    tests = [
        ("LR", LogisticRegressionNet(1470), x_flat),
        ("FFNN", FFNN(1470, (25,100, 50), "relu", N_CLASSES), x_flat),
        ("CNN", CNN(in_ch=1, out_ch=22), x2_flat)
    ]
    for name, model, x in tests:
        out = model(x)
        if out.requires_grad:
            sum_aaa = 0
            for p in model.parameters():
                sum_aaa += p.numel()
        print(f"{name}:  out {tuple(out.shape)}  params {sum_aaa}")


if __name__ == "__main__":
    #print(1)
    #skibedi()
    #shapes()
    på_skibedi_multi()



"""
FFNN
❯ python3 Networks.py
epoch 0: train loss 2.060758862108544, val acc 0.7668085106382979 val balanced acc 0.7480057302089729

epoch 5: train loss 0.12814375396598787, val acc 0.865531914893617 val balanced acc 0.7900512063810351

epoch 10: train loss 0.047377082051267956, val acc 0.8663829787234043 val balanced acc 0.7655380468935511

epoch 15: train loss 0.23039501637078047, val acc 0.854468085106383 val balanced acc 0.7645372049345472

epoch 20: train loss 0.007342166340134991, val acc 0.8757446808510638 val balanced acc 0.7701645228140733

epoch 25: train loss 0.6487761540781275, val acc 0.8348936170212766 val balanced acc 0.7799289111790827

epoch 30: train loss 0.06734093562357575, val acc 0.8663829787234043 val balanced acc 0.7725811053399734

parameters:  523622
"""

"""
CNN
❯ python3 Networks.py
epoch 1: train loss 3.046, val acc 0.104, val balanced acc 0.119  (12 s)
epoch 2: train loss 2.921, val acc 0.142, val balanced acc 0.155  (10 s)
epoch 3: train loss 2.790, val acc 0.319, val balanced acc 0.151  (10 s)
epoch 4: train loss 2.683, val acc 0.374, val balanced acc 0.177  (10 s)
epoch 5: train loss 2.604, val acc 0.357, val balanced acc 0.168  (11 s)
epoch 6: train loss 2.539, val acc 0.405, val balanced acc 0.207  (10 s)
epoch 7: train loss 2.486, val acc 0.459, val balanced acc 0.236  (10 s)
epoch 8: train loss 2.451, val acc 0.446, val balanced acc 0.234  (10 s)
epoch 9: train loss 2.407, val acc 0.467, val balanced acc 0.251  (10 s)
epoch 10: train loss 2.375, val acc 0.491, val balanced acc 0.273  (10 s)
epoch 11: train loss 2.341, val acc 0.500, val balanced acc 0.289  (10 s)
epoch 12: train loss 2.329, val acc 0.481, val balanced acc 0.283  (11 s)
epoch 13: train loss 2.294, val acc 0.465, val balanced acc 0.280  (11 s)
epoch 14: train loss 2.280, val acc 0.472, val balanced acc 0.299  (10 s)
epoch 15: train loss 2.263, val acc 0.507, val balanced acc 0.306  (11 s)
"""









"""
# CNN multi, shit measure, but the run works xd
❯ python3 Networks.py
epoch 0: train loss 2.333903578932477, val acc 0.48425531914893616, val balanced acc 0.3540648308470508

epoch 1: train loss 1.8395439508045595, val acc 0.4, val balanced acc 0.4280176767990861

epoch 2: train loss 1.6029559403128166, val acc 0.6885106382978723, val balanced acc 0.5340989831211238

epoch 3: train loss 1.3946057508252623, val acc 0.7608510638297873, val balanced acc 0.6392132600063594

epoch 4: train loss 1.2369105783119643, val acc 0.7617021276595745, val balanced acc 0.5821606808752837

epoch 5: train loss 1.1424788146834246, val acc 0.7855319148936171, val balanced acc 0.6956911179437183

epoch 6: train loss 1.0395578334723417, val acc 0.811063829787234, val balanced acc 0.6960289980286963

epoch 7: train loss 1.0212670231075192, val acc 0.7685106382978724, val balanced acc 0.6909701982482469

epoch 8: train loss 0.9371883260672927, val acc 0.8017021276595745, val balanced acc 0.7035511953697923

epoch 9: train loss 0.8602526327050691, val acc 0.8374468085106384, val balanced acc 0.7556978143834313

epoch 10: train loss 0.8449897948411526, val acc 0.828936170212766, val balanced acc 0.748179639165789

epoch 11: train loss 0.8254074259994448, val acc 0.8093617021276596, val balanced acc 0.7426974087774397

epoch 12: train loss 0.7851759228532472, val acc 0.8374468085106384, val balanced acc 0.8062441750068732

epoch 13: train loss 0.7638980082939544, val acc 0.8451063829787234, val balanced acc 0.7878131071793958

epoch 14: train loss 0.7036431555905708, val acc 0.8442553191489361, val balanced acc 0.8041890055968526

"""