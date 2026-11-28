import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 1. GPU 설정 및 시드 고정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
print(f"실행 디바이스: {device}")

# 2. 실제 데이터셋 준비 (CIFAR-10: 32x32 컬러 이미지 10종 분류)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# 실습 속도를 위해 학습 데이터 일부(10,000장)만 사용 (전체 사용 시 슬라이싱 제거)
train_subset = torch.utils.data.Subset(train_set, range(10000))
train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

# 3. 티처 모델 (깊고 채널 수가 많은 CNN)
class TeacherCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)   # 8x8 -> 중간 특징 맵 크기: (B, 128, 8, 8)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        feat = self.features(x)      # 중간 사고 과정(Feature Map) 추출
        logits = self.classifier(feat)
        return logits, feat

# 4. 스튜던트 모델 (얕고 채널 수가 적은 경량 CNN + 차원 맞춤 어댑터)
class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)   # 8x8 -> 중간 특징 맵 크기: (B, 32, 8, 8)
        )
        # [핵심] 스튜던트(32채널)의 특징 맵을 티처(128채널)와 비교하기 위한 1x1 Conv 투영 레이어
        self.regressor = nn.Conv2d(32, 128, kernel_size=1)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 10)
        )

    def forward(self, x):
        feat = self.features(x)
        projected_feat = self.regressor(feat)  # 티처와 차원을 맞춘 중간 특징 맵
        logits = self.classifier(feat)
        return logits, projected_feat

# 5. 복합 증류 손실 함수 (Hard Loss + Soft Logit Loss + Feature Loss)
def advanced_distillation_loss(s_logits, t_logits, s_feat, t_feat, labels, T=4.0, alpha=0.5, beta=0.3):
    # (1) Hard Target Loss: 실제 정답과의 오차
    hard_loss = F.cross_entropy(s_logits, labels)
    
    # (2) Soft Target Loss: 최종 출력 확률 분포 모방 (KL Divergence)
    soft_loss = F.kl_div(
        F.log_softmax(s_logits / T, dim=-1),
        F.softmax(t_logits / T, dim=-1),
        reduction='batchmean'
    ) * (T ** 2)
    
    # (3) Feature-based Loss: 티처의 중간 특징 맵(이미지의 어느 부분을 보는지) 모방 (MSE)
    feat_loss = F.mse_loss(s_feat, t_feat)
    
    # 3가지 손실을 가중합하여 반환
    return (1 - alpha) * hard_loss + alpha * soft_loss + beta * feat_loss

# 평가 함수
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total

# ==========================================
# 실행 파이프라인
# ==========================================

# [Step 1] 티처 모델 사전 학습
print("\n[1단계] 티처 모델 학습 시작...")
teacher = TeacherCNN().to(device)
opt_t = optim.Adam(teacher.parameters(), lr=1e-3)

for epoch in range(5):
    teacher.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt_t.zero_grad()
        logits, _ = teacher(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt_t.step()
print(f"-> 티처 모델 테스트 정확도: {evaluate(teacher, test_loader):.2f}%")

# [Step 2] 비교군: 증류 없이 혼자 학습한 스튜던트
print("\n[2단계] 일반 스튜던트 (증류 X) 학습 시작...")
student_solo = StudentCNN().to(device)
opt_solo = optim.Adam(student_solo.parameters(), lr=1e-3)

for epoch in range(5):
    student_solo.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt_solo.zero_grad()
        logits, _ = student_solo(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt_solo.step()
print(f"-> 일반 스튜던트(증류 X) 테스트 정확도: {evaluate(student_solo, test_loader):.2f}%")

# [Step 3] 실험군: 티처의 지식(Logits + Feature Map)을 전수받은 스튜던트
print("\n[3단계] 지식 증류 스튜던트 (Logit + Feature 증류 O) 학습 시작...")
student_kd = StudentCNN().to(device)
opt_kd = optim.Adam(student_kd.parameters(), lr=1e-3)
teacher.eval()  # 티처 고정

for epoch in range(5):
    student_kd.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt_kd.zero_grad()
        
        with torch.no_grad():
            t_logits, t_feat = teacher(x)
            
        s_logits, s_feat = student_kd(x)
        loss = advanced_distillation_loss(s_logits, t_logits, s_feat, t_feat, y)
        loss.backward()
        opt_kd.step()
print(f"-> 지식 증류 스튜던트(증류 O) 테스트 정확도: {evaluate(student_kd, test_loader):.2f}%")
