"""
pip install --upgrade transformers timm opencv-python pillow torch torchvision accelerate
huggingface-cli login
"""


import cv2
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# GitHub 클론 없이 Hugging Face transformers에서 공식 SAM 3 비디오 모델 로드
from transformers import Sam3VideoModel, Sam3VideoProcessor

# =========================================================
# 1. 재현성 시드 및 디바이스 설정
# =========================================================
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# 2. [Teacher 단계] Hugging Face SAM 3로 영상에서 정답 마스크 추출
# =========================================================
def extract_sam3_teacher_targets(video_path, text_prompt="person"):
    print(f"[1/3] Hugging Face SAM 3(Teacher) 로드 및 '{video_path}' 분석 시작...")
    
    # Hugging Face에서 가중치 및 프로세서 자동 다운로드/로드
    model_id = "facebook/sam3"
    processor = Sam3VideoProcessor.from_pretrained(model_id)
    teacher_model = Sam3VideoModel.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to(device)
    teacher_model.eval()

    # OpenCV로 동영상 프레임 읽기
    cap = cv2.VideoCapture(video_path)
    video_frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        video_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    # SAM 3 비디오 추론 세션 초기화 및 텍스트 프롬프트 입력
    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )
    inference_session = processor.add_text_prompt(
        inference_session=inference_session,
        text=text_prompt,
    )

    # 전체 영상 프레임 추적 및 마스크 수집
    teacher_masks = {}
    with torch.no_grad():
        for model_outputs in teacher_model.propagate_in_video_iterator(
            inference_session=inference_session
        ):
            processed_outputs = processor.postprocess_outputs(
                inference_session, model_outputs
            )
            frame_idx = model_outputs.frame_idx
            # 후처리된 객체 마스크 텐서 추출 (N, H, W)
            masks = processed_outputs["masks"]
            if masks is not None and len(masks) > 0:
                teacher_masks[frame_idx] = masks.detach().float().cpu()

    # GPU VRAM 확보를 위해 무거운 Teacher 모델 메모리 해제
    del teacher_model, processor, inference_session
    torch.cuda.empty_cache()
    print(f"총 {len(teacher_masks)}개 프레임의 SAM 3 마스크 추출 완료.")
    return video_frames, teacher_masks

# =========================================================
# 3. [Dataset 단계] 영상 프레임 + SAM 3 추출 마스크 결합
# =========================================================
class SAM3DistillVideoDataset(Dataset):
    def __init__(self, video_frames, teacher_masks, img_size=224):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        for frame_idx, t_mask in teacher_masks.items():
            pil_img = video_frames[frame_idx]
            
            # 여러 객체가 감지된 경우 하나의 전경 마스크로 병합 -> (1, 1, H, W)
            if t_mask.ndim == 3:
                merged_mask = t_mask.max(dim=0, keepdim=True)[0].unsqueeze(0)
            elif t_mask.ndim == 4:
                merged_mask = t_mask.max(dim=1, keepdim=True)[0]
            else:
                merged_mask = t_mask.unsqueeze(0).unsqueeze(0)

            # Student 출력 해상도(224x224)로 마스크 크기 조정
            resized_mask = F.interpolate(
                merged_mask, size=(img_size, img_size), mode="bilinear", align_corners=False
            )
            self.samples.append((pil_img, resized_mask.squeeze(0)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pil_img, t_mask = self.samples[idx]
        img_tensor = self.transform(pil_img)
        return img_tensor, t_mask

# =========================================================
# 4. [Student 모델] 실제 TinyViT 백본 기반 경량 세그멘테이션 모델
# =========================================================
class TinyViTStudentSegmenter(nn.Module):
    def __init__(self, backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True
        )
        last_channels = self.backbone.feature_info.channels()[-1] # 320채널

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(last_channels, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        feats = self.backbone(x)
        last_feat = feats[-1]                  # 중간 특징 맵(feat) 추출
        mask_logits = self.decoder(last_feat)  # 픽셀 단위 로짓(logits) 계산
        return mask_logits, last_feat

# =========================================================
# 5. 증류 손실 함수 (BCE + Dice Loss 결합)
# =========================================================
def mask_distillation_loss(s_logits, t_binary_mask):
    bce = F.binary_cross_entropy_with_logits(s_logits, t_binary_mask)

    s_probs = torch.sigmoid(s_logits)
    intersection = (s_probs * t_binary_mask).sum(dim=(1, 2, 3))
    union = s_probs.sum(dim=(1, 2, 3)) + t_binary_mask.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * intersection / union).mean()

    return bce + dice

# =========================================================
# 6. 메인 실행 파이프라인 (추출 -> 학습 -> 모델 저장)
# =========================================================
if __name__ == "__main__":
    VIDEO_PATH = "sample_video.mp4"  # 실제 분석할 영상 파일 경로
    TARGET_PROMPT = "person"         # 영상에서 찾아낼 객체 이름
    IMG_SIZE = 224
    BATCH_SIZE = 16
    EPOCHS = 10

    # 1단계: Hugging Face SAM 3로 정답 마스크 추출
    video_frames, teacher_masks = extract_sam3_teacher_targets(
        VIDEO_PATH, text_prompt=TARGET_PROMPT
    )

    # 2단계: 데이터로더 구성 (매 에포크 셔플 적용)
    dataset = SAM3DistillVideoDataset(video_frames, teacher_masks, img_size=IMG_SIZE)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3단계: TinyViT Student 모델 초기화 및 학습
    print("[2/3] TinyViT 경량 학생 모델 증류 학습 시작...")
    student = TinyViTStudentSegmenter(
        backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"
    ).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)

    for epoch in range(EPOCHS):
        student.train()
        total_loss = 0.0

        for imgs, t_masks in train_loader:
            imgs = imgs.to(device)
            t_binary = (t_masks.to(device) > 0.5).float()

            s_logits, _ = student(imgs)
            loss = mask_distillation_loss(s_logits, t_binary)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Distillation Loss: {avg_loss:.4f}")

    # 4단계: 경량화된 Student 모델 가중치 저장
    save_path = "tinyvit_sam3_distilled.pth"
    torch.save(student.state_dict(), save_path)
    print(f"[3/3] 학습 완료! 경량 모델 저장됨: {save_path}")
