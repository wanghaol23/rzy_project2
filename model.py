import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels, kernel_size=3, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class whl_model(nn.Module):
    def __init__(self, num_classes=50): 
        super().__init__()

        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 64),
            nn.MaxPool2d(2, 2),
            
            conv_block(64, 128),
            conv_block(128, 128),
            nn.MaxPool2d(2, 2),

            conv_block(128, 256),
            conv_block(256, 256),
            nn.MaxPool2d(2, 2),

            # conv_block(256, 512),
            # conv_block(512, 512),
            conv_block(256, 384),
            conv_block(384, 384),
            nn.MaxPool2d(2, 2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(0.5), 
            nn.Linear(384, num_classes) 
        )

    def forward(self, x):
        x = self.features(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)
        
        return x

# class whl_model(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(3, 6, kernel_size=3, padding=1)
#         self.conv2 = nn.Conv2d(6, 12, kernel_size=3, padding=1)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.bn1 = nn.BatchNorm2d(12)
#         self.Dropout = nn.Dropout(0.5)
#         self.conv3 = nn.Conv2d(12, 32, kernel_size=3, padding=1)
#         self.conv4 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
#         self.bn2 = nn.BatchNorm2d(64)
#         self.classifier = nn.Sequential(
#             nn.Linear(12544, 4096),
#             nn.BatchNorm1d(4096),
#             nn.ReLU(inplace = True),
#             nn.Dropout(0.5),
#             nn.Linear(4096, 512),
#             nn.BatchNorm1d(512),
#             nn.ReLU(inplace = True),
#             nn.Dropout(0.5),
#             nn.Linear(512, 50),
#         )
#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = self.bn1(x)
#         x = self.Dropout(x)
#         x = self.pool(F.relu(self.conv3(x)))
#         x = self.pool(F.relu(self.conv4(x)))
#         x = self.bn2(x)
#         x = self.Dropout(x)
#         x = torch.flatten(x, 1)
#         x = self.classifier(x)
#         return x