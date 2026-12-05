import torch
import torch.nn as nn

device="cuda"

class UNet3D(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder1 = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.encoder2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.bottleneck = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2, device=device)
        
        self.decoder2 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2, device=device)
        
        self.decoder1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.head = nn.Conv3d(16, 3, kernel_size=1, device=device)
        
    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        
        deep = self.bottleneck(self.pool(skip2))
        
        decoded2 = self.decoder2(torch.cat((skip2, self.up2(deep)), dim=1))
        decoded1 = self.decoder1(torch.cat((skip1, self.up1(decoded2)), dim=1))
        
        return self.head(decoded1)
    
class UNet3DDeep(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder1 = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.encoder2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.encoder3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.bottleneck = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(128, 128, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2, device=device)
                
        self.decoder3 = nn.Sequential(
            nn.Conv3d(128, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2, device=device)
        
        self.decoder2 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2, device=device)
        
        self.decoder1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.ReLU(),
        )
        
        self.head = nn.Conv3d(16, 3, kernel_size=1, device=device)
        
    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))

        deep = self.bottleneck(self.pool(skip3))

        decoded3 = self.decoder3(torch.cat((skip3, self.up3(deep)), dim=1))
        decoded2 = self.decoder2(torch.cat((skip2, self.up2(decoded3)), dim=1))
        decoded1 = self.decoder1(torch.cat((skip1, self.up1(decoded2)), dim=1))

        return self.head(decoded1)
    
class UNet3DWSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder1 = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.encoder2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.bottleneck = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2, device=device)
        
        self.decoder2 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2, device=device)
        
        self.decoder1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.head = nn.Conv3d(16, 3, kernel_size=1, device=device)
        
    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        
        deep = self.bottleneck(self.pool(skip2))
        
        decoded2 = self.decoder2(torch.cat((skip2, self.up2(deep)), dim=1))
        decoded1 = self.decoder1(torch.cat((skip1, self.up1(decoded2)), dim=1))
        
        return self.head(decoded1)
    
class UNet3DDeeperWSiLU(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder1 = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.encoder2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.encoder3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.encoder4 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(128, 128, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.bottleneck = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(256, 256, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up4 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2, device=device)
        
        self.decoder4 = nn.Sequential(
            nn.Conv3d(256, 128, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(128, 128, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2, device=device)
            
        self.decoder3 = nn.Sequential(
            nn.Conv3d(128, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2, device=device)
        
        self.decoder2 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(32, 32, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2, device=device)
        
        self.decoder1 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, device=device),
            nn.SiLU(),
        )
        
        self.head = nn.Conv3d(16, 3, kernel_size=1, device=device)
        
    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))

        deep = self.bottleneck(self.pool(skip4))

        decoded4 = self.decoder4(torch.cat((skip4, self.up4(deep)), dim=1))
        decoded3 = self.decoder3(torch.cat((skip3, self.up3(decoded4)), dim=1))
        decoded2 = self.decoder2(torch.cat((skip2, self.up2(decoded3)), dim=1))
        decoded1 = self.decoder1(torch.cat((skip1, self.up1(decoded2)), dim=1))

        return self.head(decoded1)