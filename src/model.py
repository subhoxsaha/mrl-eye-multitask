from torch import nn
from torchvision.models import mobilenet_v3_small

try:
    from common import TASKS, NUM_CLASSES
except ImportError:
    from .common import TASKS, NUM_CLASSES


class MultiTaskMobileNet(nn.Module):
    def __init__(self, pretrained=False, dropout=0.2, num_classes=None, tasks=None):
        super().__init__()
        self.tasks = list(tasks) if tasks is not None else list(TASKS)
        self.num_classes = dict(num_classes) if num_classes is not None else dict(NUM_CLASSES)

        # torchvision downloads ImageNet weights only when pretrained=True.
        weights = "DEFAULT" if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()
        self.heads = nn.ModuleDict({
            task: nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, self.num_classes[task]),
            )
            for task in self.tasks
        })

    def forward(self, x):
        features = self.backbone(x)
        return {task: head(features) for task, head in self.heads.items()}
