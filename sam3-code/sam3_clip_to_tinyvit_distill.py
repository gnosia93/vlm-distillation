"""

# SAM + CLIP 듀얼 증류(Dual Distillation) 기반 오픈 보캐뷸러리 세그멘테이션

## 1. 핵심 개념 요약

### L2 정규화 (`F.normalize(..., p=2, dim=1)`)
* **목적**: 벡터의 길이(크기)를 `1`로 통일하여, 신호 세기(밝기 등)의 영향을 제거하고 **방향(의미)**만 순수하게 비교하기 위함입니다.
* **차원 기준 (`dim=1`)**: `(Batch, 512, H, W)` 형태의 텐서에서 각 픽셀 위치 `(h, w)`에 깊이(Channel) 방향으로 꽂혀 있는 **512개의 숫자 기둥**을 한 묶음으로 보고 길이를 `1`로 맞춥니다. 공간 구조 `(H, W)`는 그대로 유지됩니다.
* **코사인 유사도 단순화**: 원래 코사인 유사도 공식인 $\frac{A \cdot B}{\|A\| \times \|B\|}$에서 두 벡터 모두 길이가 `1`이 되므로 분모가 `1 × 1 = 1`이 됩니다. 따라서 단순 **내적(원소별 곱셈 후 합산)**만으로 코사인 유사도를 즉시 계산할 수 있습니다.

---

## 2. 아키텍처 설계 (세그먼트 후 라벨링)

기존 픽셀 단위(Pixel-level) 예측 방식의 한계(경계선 노이즈, 배경 오분류, 해상도 불일치 등)를 해결하기 위해 **SAM(경계선)과 CLIP(의미) 두 선생님으로부터 동시에 지식을 증류받는 Dual-Head 구조**를 사용합니다.

1. **Head A (SAM 제자 - 공간/경계선 담당)**: 이미지 속 물체들의 이진 영역 마스크 `N`개를 추출합니다. `shape: (Batch, N, H, W)`
2. **Head B (CLIP 제자 - 의미/이름표 담당)**: 각 마스크 영역 내부의 픽셀 특징을 가중 평균 내어 물체별 512차원 대표 지문 `N`개를 추출합니다. `shape: (Batch, N, 512)`
3. **추론 파이프라인 (세그먼트 → 라벨링)**:
   * **1단계 (세그먼트)**: Student 단독으로 물체 덩어리(마스크)를 먼저 깔끔하게 오려냅니다.
   * **2단계 (라벨링)**: 오려낸 각 마스크의 대표 지문(`512차원`)과 텍스트 임베딩을 내적하여 마스크 단위로 이름표를 부여합니다.

---
"""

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
    num_queries: 한 이미지에서 최대 몇 개의 물체(세그먼트)를 찾을지 설정
    embed_dim: CLIP 임베딩 차원 (512)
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
  cosine_sim = (s_obj_embeds * t_clip_embeds).sum(dim=-1)  # (Batch, N)
  clip_loss = (1.0 - cosine_sim).mean()                    # 스칼라 (배치 전체 오차 평균)

  return sam_loss + clip_loss


# =========================================================
# 3. 추론 시점: 세그먼트 먼저 자르고 -> 라벨링 붙이기
# =========================================================
if __name__ == "__main__":
  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  student = SAMCLIPStudent(num_queries=10, embed_dim=512).to(DEVICE)
  student.eval()

  test_img = torch.randn(1, 3, 224, 224, device=DEVICE)
  # 텍스트 후보군: ["background", "person", "car", "kickboard"] (4개)
  text_embeds = F.normalize(torch.randn(4, 512, device=DEVICE), dim=-1)

  with torch.no_grad():
    # Student가 세그먼트 마스크(10개)와 각 마스크의 지문(10개)을 동시에 추출
    pred_masks, obj_embeds = student(test_img)

    # [1단계: 세그먼트] 0.5 이상인 영역을 이진 마스크로 확정 -> (1, 10, 224, 224)
    binary_segments = (torch.sigmoid(pred_masks) > 0.5).float()

    # [2단계: 라벨링] 10개 마스크의 지문(1, 10, 512)과 텍스트 지문(4, 512) 내적 -> (1, 10, 4)
    logits = torch.einsum("bnc,kc->bnk", obj_embeds, text_embeds)
    labels = logits.argmax(dim=-1)  # 각 세그먼트(10개)마다 0~3번 라벨 ID 부여

  print(f"추출된 세그먼트 마스크 shape: {binary_segments.shape}")
  print(f"각 세그먼트에 붙은 라벨 ID: {labels}")

 
