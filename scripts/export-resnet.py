"""Run from repo root with torch 2.3.1, torchvision 0.18.1 and onnx 1.16.2."""
import torch, torchvision, json
from pathlib import Path

out = Path("public")
weights = torchvision.models.ResNet18_Weights.DEFAULT
model = torchvision.models.resnet18(weights=weights).eval()
(out / "labels.json").write_text(json.dumps(weights.meta["categories"]))

class Explorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = model

    def forward(self, image, skip):
        m = self.net
        stem = m.relu(m.bn1(m.conv1(image)))
        maps = [stem]
        x = m.maxpool(stem)
        for stage in (m.layer1, m.layer2, m.layer3, m.layer4):
            for b in stage:
                shortcut = b.downsample(x) if b.downsample else x
                y = b.relu(b.bn1(b.conv1(x)))
                x = b.relu(b.bn2(b.conv2(y)) + skip * shortcut)
                maps.append(x)
        # For global average pooling + linear classification, Grad-CAM
        # equals ReLU of the classifier-weighted maps up to a constant.
        logits = m.fc(x.mean((2, 3)))
        cam = (x * m.fc.weight[logits.argmax(1), :, None, None]).sum(1).relu()
        return logits, cam, *maps

torch.onnx.export(Explorer().eval(), (torch.zeros(1,3,224,224), torch.ones(1)),
                  out / "network.onnx", input_names=["image","skip"],
                  output_names=["scores","cam"]+[f"m{i}" for i in range(9)], opset_version=17)
