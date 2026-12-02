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
        layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=not batch_norm)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(make_activation(activation))
        layers.append(nn.MaxPool2d(pool))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNN(nn.Module):
    """CNN for (B, C, 140, 170) input. in_channels=1: one view;
    in_channels=4: the views stacked as channels (early fusion).
    #We could potentially test the results of various pooling values
    -see kernel size to time of training and accuracy.
    """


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



class MultiViewCNN(nn.Module):
    """Parallel branches, one CNN feature per window"""
    """
    having b.head as the identity func means that this cnn doesnt compute a final output,
    but instead outputs the features themselves for the four windows from the last layer, then concatenating them
    and feeding them to a final linear layer that takes all 4 windows feature maps, then does the classification
    """
    def __init__(self, n_views: int = 4, channels: tuple[int, ...] = (16, 32, 64),
                activation: str = "relu", dropout: float = 0.3, n_classes: int = N_CLASSES):
        """
        # to learn: droppout sets teh set fraction of neurons to 0 when training
        - this is to avoid overfitting, and overly much reliance on a single neuron.
        - we do not use it during testing and validation.
        """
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
        lis_branches = []
        for _ in range(n_views):
            lis_branches.append(CNN(in_channels=1,n_classes=n_classes))
        self.branches = nn.ModuleList(lis_branches)

        def forward(self,x):
            logits = []
            for v,cnn in enumerate(self.branches):
                logits.append(cnn(x[:,v:v+1]))
            return torch.stack(logits,dim=1)

        def predict_prob(self,x):
            logits = self(x)
            probabilities = torch.softmax(logits,dim=-1)
            return probabilities.mean(dim=1)




# next add 4 view softvoting?

if __name__ == "__main__":
    # model = FFNN( n_features=1000, hidden=(256, 128, 64), activation="relu", n_classes=5)
    # print("FFNN model inspection")
    # print(model)
    print("single CNN model inspection")
    model = CNN(in_channels=1, channels=(16, 32, 64), activation="relu", dropout=0.3, n_classes=N_CLASSES)
    print(model)

