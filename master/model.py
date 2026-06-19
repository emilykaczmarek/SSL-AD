import math
import itertools
import torch
import torch.nn as nn
from monai.networks.nets import resnet18

class SimpleResNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = resnet18(pretrained=False)

        for m in resnet.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False

        resnet.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1]) 
        self.feature_dim = resnet.fc.in_features

    def forward(self, x):
        return self.backbone(x).flatten(1)

class TOV_Model(nn.Module):
    def __init__(self, feature_dim=512, classifier_output=1, num_scans=4):
        super().__init__()
        self.num_scans = num_scans
        self.backbone = SimpleResNetBackbone()
        self.classifier = nn.Sequential(
            nn.Linear(num_scans * feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, classifier_output)
        )

    def forward(self, x):
        """
        x: (B, 3, 1, D, H, W)
        """
        feats = [self.backbone(x[:, i].unsqueeze(1)) for i in range(self.num_scans)]
        concat = torch.cat(feats, dim=1)
        return self.classifier(concat)


class TOP_Model(nn.Module):
    def __init__(self, feature_dim=512, time=False):
        super().__init__()
        self.time = time
        self.backbone = SimpleResNetBackbone()

        # Heads for different tuple lengths
        self.heads = nn.ModuleDict({
            "2": nn.Sequential(nn.Linear(2 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 2)),
            "3": nn.Sequential(nn.Linear(3 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 6)),
            "4": nn.Sequential(nn.Linear(4 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 24))
        })

    def forward(self, x, time_value=None):
        """
        x: (B, T, 1, D, H, W), where T in {2, 3, 4} and is consistent across batch
        """
        t = x.shape[1]
        feats = [self.backbone(x[:, i].unsqueeze(1)) for i in range(t)]
        concat = torch.cat(feats, dim=1)
        
        head = self.heads[str(t)]
        x = head[0](concat)  
        x = head[1](x) 

        if self.time and time_value is not None:
            time_value = time_value.view(time_value.shape[0], -1) 
            x = torch.cat([x, time_value], dim=1)  

        x = head[2](x) 
        return x


class TOPC_Model(nn.Module):
    def __init__(self, feature_dim=512, projection_dim=128, time=False):
        super().__init__()
        self.backbone =  SimpleResNetBackbone()
        self.time = time
        self.permutation_classes = {
            n: list(itertools.permutations(range(n)))
            for n in [2, 3, 4]
        }

        self.simclr_head = nn.Sequential(
                nn.Linear(feature_dim, projection_dim),
                nn.ReLU(),
                nn.Linear(projection_dim, projection_dim)
        )

        # Heads for different tuple lengths
        self.heads = nn.ModuleDict({
            "2": nn.Sequential(nn.Linear(2 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 2)),
            "3": nn.Sequential(nn.Linear(3 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 6)),
            "4": nn.Sequential(nn.Linear(4 * feature_dim, 256), nn.ReLU(), nn.Linear(256, 24))
        })

    def order_class_index(self, order):
        order_tuple = tuple(order.tolist())
        return self.permutation_classes[len(order)].index(order_tuple)

    def downstream_eval(self, x, time_value=None):
        """
        x: (B, T, 1, D, H, W), where T is the number of input timepoints
        Returns: logits of shape (B, C) where C is number of permutation classes
        """
        T = x.shape[1]
        feats = [self.backbone(x[:, i].unsqueeze(1)) for i in range(T)] 
        feats = torch.stack(feats, dim=1) 
        concat_feats = feats.view(feats.size(0), -1) 
        
        head = self.heads[str(T)]
        x = head[0](concat_feats)
        x = head[1](x)

        if self.time and time_value is not None:
            time_value = time_value.view(time_value.shape[0], -1) 
            x = torch.cat([x, time_value], dim=1)

        x = head[2](x) 
        return x


    def forward(self, x1, x2):
        """
        x: (B, T, 1, D, H, W), where T in {2, 3, 4} and is consistent across batch
        """
        t = x1.shape[1]
        encode1 = [self.backbone(x1[:, i].unsqueeze(1)) for i in range(t)] 
        encode2 = [self.backbone(x2[:, i].unsqueeze(1)) for i in range(t)]

        t_idx = torch.randint(0, t, (1,)).item()
        simclr1 = self.simclr_head(encode1[t_idx])
        simclr2 = self.simclr_head(encode2[t_idx])

        feats2 = torch.stack(encode2, dim=1)

        perm_class_labels = []
        perm_z_list = []
        for i in range(feats2.size(0)):
            perm = torch.randperm(t, device=feats2.device)
            f_perm = feats2[i, perm]
            class_idx = self.order_class_index(perm)
            perm_class_labels.append(class_idx)
            perm_z_list.append(f_perm)

        features_perm = torch.stack(perm_z_list)
        concat_perm = features_perm.view(features_perm.size(0), -1)
        perm_logits = self.heads[str(t)](concat_perm)
        perm_labels = torch.tensor(perm_class_labels)

        return simclr1, simclr2, perm_logits, perm_labels 


if __name__ == "__main__":
    pass