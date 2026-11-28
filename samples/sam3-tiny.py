import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import Sam3Model, Sam3Processor
import timm
from PIL import Image
import numpy as np

# 1. GPU 및 혼합 정밀도(AMP) 설정 (SAM 3는 무거우므로 bf16/fp16 필수)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print(f"실행 디바이스: {device} | 정밀도: {dtype}")

# 2. [Teacher] 실제 Hugging Face SAM 3 모델 로드 및 동결
model_id = "facebook/sam3"
processor = Sam3Processor.from_pretrained(model_id)
teacher_sam3 = Sam3Model.from_pretrained(model_id, torch_dtype=dtype).to(device)
teacher_sam3.eval()

# 티처 모델의 모든 파라미터 학습 비활성화 (VRAM 절약)
for param in teacher_sam3.parameters():
    param.requires_grad = False

# 3. [Student] 경량 Tiny 모델 정의 (TinyViT + 차원 정렬 어댑터)
class TinySAM3Student(nn.Module):
    def __init__(self, teacher_out_channels=256):
        super().__init__()
        # timm에서 가벼운 TinyViT 백본 로드 (features_only=True로 중간 특징 맵 추출)
        self.backbone = timm.create_model(
            "tiny_vit_21m_512.dist_in22k_ft_in1k",
            pretrained=True,
            features_only=True
        )
        # TinyViT 마지막 스테이지 채널 수 확인 (보통 576)
        student_out_channels = self.backbone.feature_info.channels()[-1]
        
        # SAM 3의 Vision Encoder 출력 채널(256) 및 공간 해상도와 맞추기 위한 1x1 Conv 어댑터
        self.adapter = nn.Sequential(
            nn.Conv2d(student_out_channels, teacher_out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(teacher_out_channels)
        )

    def forward(self, pixel_values, target_hw):
        # 스튜던트 백본 통과 -> 마지막 스테이지 특징 맵 선택
        feats = self.backbone(pixel_values)[-1]
        # 채널 차원 정렬 (예: 576 -> 256)
        aligned_feats = self.adapter(feats)
        # 티처 특징 맵의 가로/세로 해상도(H, W)와 정확히 일치하도록 보간(Interpolate)
        aligned_feats = F.interpolate(
            aligned_feats, size=target_hw, mode="bilinear", align_corners=False
        )
        return aligned_feats

# 4. 효율적인 백본 증류 손실 함수 (방향성 Cosine + 크기 MSE 결합)
def sam_encoder_distill_loss(s_feat, t_feat):
    # 공간 차원(H, W)을 평탄화하여 각 패치 임베딩 벡터 비교: (B, C, H*W)
    B, C, H, W = t_feat.shape
    s_flat = s_feat.view(B, C, -1)
    t_flat = t_feat.view(B, C, -1)
    
    # 1) 방향성(각도) 정렬: Cosine Similarity Loss
    cos_sim = F.cosine_similarity(s_flat, t_flat, dim=1)  # 채널 방향 유사도
    cosine_loss = (1.0 - cos_sim).mean()
    
    # 2) 값의 크기 정렬: Smooth L1 / MSE Loss
    mse_loss = F.mse_loss(s_feat, t_feat)
    
    return cosine_loss + 0.5 * mse_loss

# 5. 실습용 이미지 데이터셋 (실전에서는 내 이미지 폴더 경로로 교체)
class DummyImageDataset(Dataset):
    def __init__(self, num_samples=32):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 512x512 랜덤 RGB 이미지 생성 (실전: Image.open(img_path).convert("RGB"))
        img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        image = Image.fromarray(img_array)
        # SAM 3 전용 프로세서로 전처리
        inputs = processor(images=image, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)

train_loader = DataLoader(DummyImageDataset(num_samples=16), batch_size=2, shuffle=True)

# 6. 스튜던트 초기화 및 학습 루프 실행
# 먼저 더미 입력 1회 통과로 SAM 3 비전 인코더의 출력 채널 수(C) 자동 확인
with torch.no_grad():
    sample_px = next(iter(train_loader))[:1].to(device, dtype=dtype)
    sample_t_out = teacher_sam3.get_image_embeddings(pixel_values=sample_px)
    # get_image_embeddings 반환 형태가 튜플/텐서인 경우 대응
    t_feat_sample = sample_t_out[0] if isinstance(sample_t_out, (tuple, list)) else sample_t_out
    teacher_channels = t_feat_sample.shape[1]

student = TinySAM3Student(teacher_out_channels=teacher_channels).to(device)
optimizer = optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-2)

print(f"\n--- SAM 3 ({teacher_channels}ch) -> TinyViT 증류 학습 시작 ---")
epochs = 3

for epoch in range(epochs):
    student.train()
    total_loss = 0.0
    
    for pixel_values in train_loader:
        pixel_values = pixel_values.to(device)
        optimizer.zero_grad()
        
        # [Teacher 추론] SAM 3 비전 인코더에서 이미지 임베딩(특징 맵) 추출
        with torch.no_grad():
            t_out = teacher_sam3.get_image_embeddings(
                pixel_values=pixel_values.to(dtype=dtype)
            )
            t_feat = t_out[0] if isinstance(t_out, (tuple, list)) else t_out
            t_feat = t_feat.float()  # 손실 계산 안정성을 위해 fp32로 변환
            
        # [Student 추론] TinyViT가 동일한 이미지의 특징 맵 예측
        target_hw = (t_feat.shape[2], t_feat.shape[3])
        s_feat = student(pixel_values, target_hw=target_hw)
        
        # [증류 손실 계산 및 역전파]
        loss = sam_encoder_distill_loss(s_feat, t_feat)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch [{epoch+1}/{epochs}] | Encoder Distillation Loss: {total_loss / len(train_loader):.4f}")

# 7. 증류 완료된 Tiny 백본 가중치 저장
torch.save(student.state_dict(), "tiny_sam3_student.pth")
print("--- 증류 완료 및 모델 저장 성공 ---")
