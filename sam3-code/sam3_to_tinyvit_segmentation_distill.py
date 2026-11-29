"""
SAM + CLIP 듀얼 증류(Dual Distillation) 기반 오픈 보캐뷸러리 세그멘테이션 전체 파이프라인

1. SAMCLIPStudent: TinyViT 백본 기반 경량 학생 모델 (마스크 추출 + 마스크별 CLIP 의미 임베딩 추출)
2. dual_distillation_loss: SAM(경계선) + CLIP(의미) 동시 지식 증류 손실 함수
3. TeacherDataGenerator: SAM 마스크를 이용해 CLIP 이미지 인코더로부터 물체별 정답 임베딩 추출 및 텍스트 인코딩
4. train_one_step & 추론(Inference) 실행 예제
"""

import open_clip
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. SAM(경계선) + CLIP(의미) 듀얼 증류 Student 모델
# =========================================================
class SAMCLIPStudent(nn.Module):

  def __init__(
      self,
      num_queries=20,
      embed_dim=512,
      backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k",
  ):
    """
    Args:
      num_queries: 한 이미지에서 최대 몇 개의 물체(세그먼트)를 찾을지 설정
      embed_dim: Teacher(CLIP)의 임베딩 차원 수 (ViT-B-32 기준 512)
      backbone_name: timm 경량 백본 모델명
    """
    super().__init__()
    self.backbone = timm.create_model(
        backbone_name, pretrained=True, features_only=True
    )
    last_ch = self.backbone.feature_info.channels()[-1]

    # [공간 복원 디코더] 채널 병목을 방지하고 해상도를 점진적으로 복원
    self.pixel_decoder = nn.Sequential(
        nn.Conv2d(last_ch, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        nn.Conv2d(256, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
    )

    # [Head A: SAM 제자] 물체별 마스크(영역) 예측기 -> (Batch, num_queries, H, W)
    self.mask_head = nn.Conv2d(128, num_queries, kernel_size=1)

    # [Head B: CLIP 제자] 픽셀별 의미 특징 추출기 -> (Batch, 512, H, W)
    self.clip_head = nn.Conv2d(128, embed_dim, kernel_size=1)

  def forward(self, x):
    feats = self.backbone(x)
    decoded = self.pixel_decoder(feats[-1])
    # 원본 입력 이미지 해상도(H, W)와 정확히 일치시킴
    decoded = F.interpolate(
        decoded, size=x.shape[2:], mode="bilinear", align_corners=False
    )

    # 1) 세그먼트 결과 (Logits): shape (Batch, N, H, W)
    pred_masks = self.mask_head(decoded)

    # 2) 픽셀 의미 특징 (깊이 방향 L2 정규화): shape (Batch, 512, H, W)
    pixel_embeds = F.normalize(self.clip_head(decoded), p=2, dim=1)

    # 3) 예측된 마스크 영역별로 픽셀 의미 특징을 뭉쳐서 '마스크별 대표 지문' 추출
    prob_masks = torch.sigmoid(pred_masks)                        # (Batch, N, H, W)
    mask_areas = prob_masks.sum(dim=(2, 3), keepdim=True) + 1e-6  # (Batch, N, 1, 1)

    # 각 마스크(N)에 해당하는 CLIP 임베딩(512) 가중 평균 -> shape: (Batch, N, 512)
    obj_embeds = (
        torch.einsum("bnhw,bchw->bnc", prob_masks, pixel_embeds)
        / mask_areas.squeeze(-1)
    )
    # 평균 연산 후 줄어든 벡터 길이를 다시 1로 정규화
    obj_embeds = F.normalize(obj_embeds, p=2, dim=-1)

    return pred_masks, obj_embeds


# =========================================================
# 2. 듀얼 증류 손실 함수 (SAM Loss + CLIP Loss)
# =========================================================
def dual_distillation_loss(
    s_masks, s_obj_embeds, t_sam_masks, t_clip_embeds
):
  """
  Args:
    s_masks: Student 예측 마스크 (Batch, N, H, W)
    s_obj_embeds: Student 예측 물체별 지문 (Batch, N, 512)
    t_sam_masks: SAM 선생님이 뽑은 정답 마스크 (Batch, N, H, W)
    t_clip_embeds: CLIP 선생님이 뽑은 물체별 정답 지문 (Batch, N, 512)
  """
  # 1) SAM 증류 손실 (경계선/세그먼트 모방 학습)
  sam_loss = F.binary_cross_entropy_with_logits(s_masks, t_sam_masks)

  # 2) CLIP 증류 손실 (물체별 이름표 의미 모방 학습)
  t_clip_embeds = F.normalize(t_clip_embeds, p=2, dim=-1)

  # 코사인 유사도 = (A · B) / (|A| x |B|)
  # 두 벡터가 이미 L2 정규화되어 분모(|A| x |B|)가 1이므로, 내적(엘리먼트 곱 후 합산)만 수행
  cosine_sim = (s_obj_embeds * t_clip_embed_safe(t_clip_embeds)).sum(dim=-1)  # (Batch, N)
  clip_loss = (1.0 - cosine_sim).mean()                                      # 스칼라 (배치 전체 오차 평균)

  return sam_loss + clip_loss


def t_clip_embed_safe(t_clip_embeds):
  """빈 마스크(영벡터)에 대한 정규화 안전 처리"""
  return F.normalize(t_clip_embeds, p=2, dim=-1)


# =========================================================
# 3. 선생님(SAM + CLIP)으로부터 증류용 정답 데이터 생성기
# =========================================================
class TeacherDataGenerator:

  def __init__(self, device="cuda"):
    self.device = device
    # CLIP 선생님 로드 (이미지 인코더 + 텍스트 인코더)
    self.clip_model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
    )
    self.clip_model.eval()
    self.tokenizer = open_clip.get_tokenizer("ViT-B-32")

    # CLIP 표준 정규화 상수
    self.register_clip_norm()

  def register_clip_norm(self):
    self.clip_mean = torch.tensor(
        [0.48145466, 0.4578275, 0.40821073], device=self.device
    ).view(1, 3, 1, 1)
    self.clip_std = torch.tensor(
        [0.26862954, 0.26130258, 0.27577711], device=self.device
    ).view(1, 3, 1, 1)

  @torch.no_grad()
  def extract_teacher_targets(self, raw_images, sam_masks):
    """
    SAM 마스크로 물체를 오려낸 뒤 CLIP 이미지 인코더로 물체별 정답 512차원 지문 추출
    Args:
      raw_images: 원본 이미지 텐서 (Batch, 3, H, W), 값 범위 [0, 1]
      sam_masks: SAM 선생님이 추출한 이진 마스크 (Batch, N, H, W)
    Returns:
      t_clip_embeds: (Batch, N, 512)
    """
    B, N, H, W = sam_masks.shape
    t_clip_embeds = torch.zeros((B, N, 512), device=self.device)

    for b in range(B):
      for n in range(N):
        mask = sam_masks[b, n]  # (H, W)
        if mask.sum() < 10:     # 빈 마스크(패딩)는 건너뜀
          continue

        # 1) 배경을 지우고 물체 영역만 남김 (마스킹)
        masked_img = raw_images[b] * mask.unsqueeze(0)  # (3, H, W)

        # 2) 물체가 있는 바운딩 박스 영역만 타이트하게 잘라냄(Crop)
        y_idx, x_idx = torch.where(mask > 0.5)
        y1, y2 = y_idx.min(), y_idx.max() + 1
        x1, x2 = x_idx.min(), x_idx.max() + 1
        cropped_obj = masked_img[:, y1:y2, x1:x2]

        # 3) CLIP 입력 크기(224x224)로 리사이즈 및 정규화 후 CLIP 이미지 인코더 통과
        clip_input = F.interpolate(
            cropped_obj.unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        clip_input = (clip_input - self.clip_mean) / self.clip_std
        feat = self.clip_model.encode_image(clip_input)  # (1, 512)
        t_clip_embeds[b, n] = F.normalize(feat.squeeze(0), dim=-1)

    return t_clip_embeds

  @torch.no_grad()
  def encode_text_labels(self, label_names):
    """추론 시 사용할 텍스트 라벨들을 512차원 지문으로 변환"""
    tokens = self.tokenizer(label_names).to(self.device)
    text_embeds = self.clip_model.encode_text(tokens)
    return F.normalize(text_embeds, dim=-1)


# =========================================================
# 4. 실제 학습(Training) 1스텝 함수
# =========================================================
def train_one_step(student, teacher_gen, optimizer, images, sam_masks):
  student.train()
  optimizer.zero_grad()

  # 1) 선생님(CLIP)이 SAM 마스크 영역별 정답 512차원 지문 생성
  t_clip_embeds = teacher_gen.extract_teacher_targets(images, sam_masks)

  # 2) 학생(Student) 모델 예측
  s_masks, s_obj_embeds = student(images)

  # 3) 듀얼 증류 오차 계산 및 역전파 학습
  loss = dual_distillation_loss(s_masks, s_obj_embeds, sam_masks, t_clip_embeds)
  loss.backward()
  optimizer.step()

  return loss.item()


# =========================================================
# 5. 전체 파이프라인 실행 예제 (학습 + 단독 추론)
# =========================================================
if __name__ == "__main__":
  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  NUM_QUERIES = 10

  # 모델 및 선생님 초기화
  student = SAMCLIPStudent(num_queries=NUM_QUERIES, embed_dim=512).to(DEVICE)
  teacher_gen = TeacherDataGenerator(device=DEVICE)
  optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)

  # --- [A] 학습 시뮬레이션 (더미 데이터) ---
  dummy_images = torch.rand(2, 3, 224, 224, device=DEVICE)  # [0, 1] 범위 이미지 2장
  dummy_sam_masks = (
      torch.rand(2, NUM_QUERIES, 224, 224, device=DEVICE) > 0.8
  ).float()

  loss_val = train_one_step(
      student, teacher_gen, optimizer, dummy_images, dummy_sam_masks
  )
  print(f"[학습 완료] 1 Step Dual Distillation Loss: {loss_val:.4f}")

  # --- [B] 추론 시점 (SAM, CLIP 이미지 인코더 없이 Student 단독 실행!) ---
  student.eval()
  candidate_labels = ["background", "person", "car", "kickboard"]
  # 텍스트 후보군만 사전에 1회 인코딩하여 저장
  text_embeds = teacher_gen.encode_text_labels(candidate_labels)  # (4, 512)

  test_img = torch.rand(1, 3, 224, 224, device=DEVICE)
  with torch.no_grad():
    # Student가 세그먼트 마스크(10개)와 각 마스크의 지문(10개)을 동시에 추출
    pred_masks, obj_embeds = student(test_img)

    # 1단계(세그먼트): 0.5 이상인 영역을 이진 마스크로 확정 -> (1, 10, 224, 224)
    binary_segments = (torch.sigmoid(pred_masks) > 0.5).float()

    # 2단계(라벨링): 10개 마스크의 지문(1, 10, 512)과 텍스트 지문(4, 512) 내적 -> (1, 10, 4)
    logits = torch.einsum("bnc,kc->bnk", obj_embeds, text_embeds)
    pred_label_ids = logits.argmax(dim=-1).squeeze(0)  # (10,)

  print(f"[추론 완료] 추출된 세그먼트 마스크 shape: {binary_segments.shape}")
  for idx, label_id in enumerate(pred_label_ids):
    print(f" - 세그먼트 #{idx}: {candidate_labels[label_id.item()]}")
