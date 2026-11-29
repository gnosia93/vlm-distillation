"""
응답 기반 지식 증류(Response-based Knowledge Distillation), 오프라인 의사 라벨링(Offline Pseudo-Labeling)

터미널 사전 설치:
pip install --upgrade transformers timm opencv-python pillow torch torchvision accelerate
hf auth login
"""

import os
import platform

# Mac MPS 미지원 연산 발생 시 자동으로 CPU 우회 처리
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import gc
import cv2
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

# =========================================================
# 1. 디바이스 자동 감지 (NVIDIA GPU / Mac mini M4 / CPU)
# =========================================================
def setup_runtime():
    torch.manual_seed(42)

    # 1) NVIDIA GPU (Windows / Linux)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        config = {
            "batch_size": 16 if vram_gb >= 12 else 8,
            "frame_stride": 1 if vram_gb >= 12 else 2,
            "max_frames": 500 if vram_gb >= 12 else 250,
            "num_workers": 2 if platform.system() == "Linux" else 0,
        }
        print(f"✅ [NVIDIA GPU] {torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB) | dtype={dtype}")

    # 2) Mac (Mac mini M4 기준 최적화)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.bfloat16  # M4 하드웨어 네이티브 bfloat16 사용
        ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
        config = {
            "batch_size": 16 if ram_gb >= 24 else 8,
            "frame_stride": 1 if ram_gb >= 24 else 2,
            "max_frames": 400 if ram_gb >= 24 else 250,
            "num_workers": 0,
        }
        print(f"✅ [Mac mini M4] Apple Silicon MPS ({ram_gb:.0f}GB RAM) | dtype={dtype}")

    # 3) CPU 전용
    else:
        device = torch.device("cpu")
        dtype = torch.float32
        config = {
            "batch_size": 4,
            "frame_stride": 5,
            "max_frames": 100,
            "num_workers": 0,
        }
        print(f"⚠️ [CPU] GPU 가속 미지원 환경 | dtype={dtype}")

    return device, dtype, config

def clear_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

DEVICE, MODEL_DTYPE, CFG = setup_runtime()

# =========================================================
# 2. [Teacher 단계] Hugging Face SAM 3로 영상에서 정답 마스크 추출
# =========================================================
def extract_sam3_teacher_targets(video_path, text_prompt="person", frame_stride=1, max_frames=300):
    print(f"\n[1/3] Hugging Face SAM 3(Teacher) 로드 및 '{video_path}' 분석 시작...")
    
    model_id = "facebook/sam3"
    processor = Sam3VideoProcessor.from_pretrained(model_id)
    teacher_model = Sam3VideoModel.from_pretrained(
        model_id, torch_dtype=MODEL_DTYPE
    ).to(DEVICE)
    teacher_model.eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"영상 파일을 열 수 없습니다: {video_path}")
        
    video_frames = []
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_stride == 0:
            video_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if len(video_frames) >= max_frames:
                print(f"⚠️ 메모리 보호를 위해 최대 {max_frames}프레임까지만 로드합니다.")
                break
        idx += 1
    cap.release()
    print(f"총 {len(video_frames)} 프레임 로드 완료 (stride={frame_stride}).")

    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=DEVICE,
        dtype=MODEL_DTYPE,
    )
    inference_session = processor.add_text_prompt(
        inference_session=inference_session,
        text=text_prompt,
    )

    teacher_masks = {}
    with torch.no_grad():
        for model_outputs in teacher_model.propagate_in_video_iterator(
            inference_session=inference_session
        ):
            processed_outputs = processor.postprocess_outputs(
                inference_session, model_outputs
            )
            frame_idx = model_outputs.frame_idx
            masks = processed_outputs["masks"]
            if masks is not None and len(masks) > 0:
                teacher_masks[frame_idx] = masks.detach().float().cpu()

    del teacher_model, processor, inference_session
    clear_memory(DEVICE)
    print(f"총 {len(teacher_masks)}개 프레임의 SAM 3 마스크 추출 완료.")
    return video_frames, teacher_masks

# =========================================================
# 3. [Dataset 단계] 영상 프레임 + SAM 3 추출 마스크 결합
# =========================================================
class SAM3DistillVideoDataset(Dataset):
    def __init__(self, video_frames, teacher_masks, img_size=224):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),   # PIL.Image의 가로·세로 크기를 (img_size, img_size)로 맞춥니다. (아직 PIL.Image 상태)
            transforms.ToTensor(),                # PIL.Image의 (높이, 너비, 채널=3) 순서를 PyTorch 규격인 (3, img_size, img_size) 텐서로
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])   # 텐서의 모양 (3, img_size, img_size)는 그대로 유지한 채, 각 채널(R, G, B)의 숫자 분포만 평균 0, 표준편차 1 근처로 맞춰
        ])

        for frame_idx, t_mask in teacher_masks.items():
            pil_img = video_frames[frame_idx]
            
            if t_mask.ndim == 3:  # (객체수, H, W) -> (배치=1, 채널(객체수)=1, H, W)
                merged_mask = t_mask.max(dim=0, keepdim=True).unsqueeze(0)        # unsqueenze(0) 0번 인덱스에 1을 추가 (차원늘림) 
            elif t_mask.ndim == 4:   # (1, 채널(객채수), H, W)
                merged_mask = t_mask.max(dim=1, keepdim=True)
            else:   # (H, W) -> (1, 1, H, W)
                merged_mask = t_mask.unsqueeze(0).unsqueeze(0)

            resized_mask = F.interpolate(         # PyTorch 텐서 형태의 이미지나 마스크의 가로·세로 해상도(크기)를 원하는 규격으로 확대하거나 축소(리사이즈)해 주는 함수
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
# 4. [Student 모델] TinyViT 백본 기반 경량 세그멘테이션 모델
# =========================================================

"""
경량 비전 트랜스포머(TinyViT-5M)를 인코더(특징 추출기)로 삼아 이미지를 1/32 크기로 압축해 핵심 의미를 파악한 뒤, 
5단계의 업샘플링(ConvTranspose2d) 디코더를 통해 다시 원래 이미지 크기의 1채널 마스크로 복원해 내는 초경량 세그멘테이션(Student) 모델
"""

class TinyViTStudentSegmenter(nn.Module):
    def __init__(self, backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True
        )
        last_channels = self.backbone.feature_info.channels()[-1]

        """
        feats = [
        feats,  # [Stage 1] shape: (Batch,  64, 56, 56) -> 1/4 크기 (선, 모서리, 색깔)
        feats,  # [Stage 2] shape: (Batch, 128, 28, 28) -> 1/8 크기 (무늬, 질감, 윤곽선)
        feats,  # [Stage 3] shape: (Batch, 160, 14, 14) -> 1/16 크기 (눈·코·입, 바퀴 등 부품)
        feats,  # [Stage 4] shape: (Batch, 320,  7,  7) -> 1/32 크기 ("여기에 사람이 있다"는 핵심 의미)     
        ]

        • self.backbone.feature_info.channels(): 백본 모델의 각 단계(Stage)별 채널 개수를 미리 적어둔 설계 명세서 리스트를 반환
    	   • 결과 예시: [64, 128, 160, 320] (단순한 숫자 리스트) 
        • [-1]: 그 숫자 리스트에서 맨 마지막 숫자(320) 하나만 꺼냄. <--- Stage 4 의 채널수 
        """



        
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
        last_feat = feats[-1]
        mask_logits = self.decoder(last_feat)
        return mask_logits, last_feat

# =========================================================
# 5. 증류 손실 함수 (BCE + Dice Loss 결합)
# =========================================================
"""
• BCE Loss: 224 × 224개의 모든 픽셀 칸을 하나씩 돌아다니며, 각 점(픽셀)이 틀릴 때마다 개별적으로 벌점을 매겨 평균을 내는 방식
• Dice Loss: 개별 점의 억울함은 따지지 않고, 정답 도형과 예측 도형 전체를 겹쳐놓고 "전체 모양이 몇 퍼센트나 어긋났는가"로 덩어리째 벌점을 매기는 방식
"""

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
    VIDEO_PATH = "sample_video.mp4"
    TARGET_PROMPT = "person"
    IMG_SIZE = 224
    EPOCHS = 10

    # 1단계: Hugging Face SAM 3로 정답 마스크 추출
    video_frames, teacher_masks = extract_sam3_teacher_targets(
        VIDEO_PATH,
        text_prompt=TARGET_PROMPT,
        frame_stride=CFG["frame_stride"],
        max_frames=CFG["max_frames"]
    )

    if len(teacher_masks) == 0:
        raise ValueError(f"영상에서 '{TARGET_PROMPT}' 객체를 찾지 못했습니다.")

    # 2단계: 데이터로더 구성
    dataset = SAM3DistillVideoDataset(video_frames, teacher_masks, img_size=IMG_SIZE)
    train_loader = DataLoader(
        dataset,
        batch_size=CFG["batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=(DEVICE.type == "cuda")
    )

    # 3단계: TinyViT Student 모델 초기화 및 학습
    print(f"\n[2/3] TinyViT 경량 학생 모델 증류 학습 시작 (Device: {DEVICE}, Batch: {CFG['batch_size']})...")
    student = TinyViTStudentSegmenter(
        backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)

    for epoch in range(EPOCHS):
        student.train()
        total_loss = 0.0

        for imgs, t_masks in train_loader:
            imgs = imgs.to(DEVICE)
            t_binary = (t_masks.to(DEVICE) > 0.5).float()

            s_logits, _ = student(imgs)
            loss = mask_distillation_loss(s_logits, t_binary)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Distillation Loss: {avg_loss:.4f}")

    # 4단계: 모든 환경 호환을 위해 CPU 텐서로 저장
    save_path = "tinyvit_student_segmenter.pth"
    student_cpu_state = {k: v.cpu() for k, v in student.state_dict().items()}
    torch.save(student_cpu_state, save_path)
    print(f"\n[3/3] 증류 학습 완료! 경량 학생 모델 저장 경로: {save_path}")
