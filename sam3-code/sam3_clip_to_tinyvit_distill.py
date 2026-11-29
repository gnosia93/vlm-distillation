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
# 1. CLIP 지식을 품는 오픈 보캐뷸러리 Student 모델
# =========================================================
class TinyViTOpenVocabStudent(nn.Module):

  def __init__(
      self, embed_dim=512, backbone_name="tiny_vit_5m_224.dist_in22k_ft_in1k"
  ):
    """
        embed_dim: Teacher(CLIP)의 임베딩 차원 수 (보통 512)
        출력 채널을 클래스 개수가 아닌 '의미 지문 차원(512)'으로 고정!
        """
    super().__init__()
    self.backbone = timm.create_model(
        backbone_name, pretrained=True, features_only=True
    )
    last_channels = self.backbone.feature_info.channels()[-1]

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
        # [핵심] 출력 채널을 512차원 CLIP 의미 벡터 공간으로 설정
        nn.ConvTranspose2d(32, embed_dim, kernel_size=4, stride=2, padding=1),
    )

  def forward(self, x):
    feats = self.backbone(x)
    # 픽셀별 512차원 의미 특징 맵 출력 -> shape: (Batch, 512, H, W)
    pixel_embeddings = self.decoder(feats[-1])
    # 코사인 유사도 계산을 위해 벡터 길이를 1로 정규화(L2 Normalize)
    return F.normalize(pixel_embeddings, p=2, dim=1)


# =========================================================
# 2. 특징 증류 손실 함수 (Teacher CLIP 임베딩 모방 학습)
# =========================================================
def clip_embedding_distillation_loss(
    s_pixel_embeds, t_binary_mask, t_clip_embed
):
  """
    s_pixel_embeds: 학생이 예측한 픽셀별 512차원 벡터, shape (Batch, 512, H, W)
    t_binary_mask: SAM 3가 뽑아준 물체 위치 마스크, shape (Batch, 1, H, W)
    t_clip_embed: Teacher(CLIP)가 해당 물체에서 뽑은 정답 512차원 지문, shape (Batch, 512)
    """
  # 1) 물체 영역(t_binary_mask == 1)에 해당하는 학생의 픽셀 벡터들만 평균 내어 추출
  mask_area = t_binary_mask.sum(dim=(2, 3)) + 1e-6  # (Batch, 1)
  s_obj_embed = (s_pixel_embeds * t_binary_mask).sum(dim=(2, 3)) / mask_area   # (Batch, 512)
  s_obj_embed = F.normalize(s_obj_embed, p=2, dim=1)  # (Batch, 512)

  # 2) 학생이 만든 물체 지문과 선생님(CLIP)의 정답 지문이 얼마나 일치하는지 코사인 유사도 계산
  # 완전히 일치하면 cosine_sim = 1.0 -> Loss = 0.0
  t_clip_embed = F.normalize(t_clip_embed, p=2, dim=1)

  # 코사인 유사도 = (A · B) / (|A| x |B|)
  # 두 벡터가 이미 L2 정규화되어 분모(|A| x |B|)가 1이므로, 내적(엘리먼트 곱 후 합산)만 수행
  cosine_sim = (s_obj_embed * t_clip_embed).sum(dim=1)      # (Batch,) 
  distill_loss = (1.0 - cosine_sim).mean()                  # 이번 배치에 들어있는 이미지들의 오차 평균값

  return distill_loss


# =========================================================
# 3. 추론 시점 (CLIP 이미지 인코더 없이 Student 단독 실행!)
# =========================================================
if __name__ == "__main__":
  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  student = TinyViTOpenVocabStudent(embed_dim=512).to(DEVICE)
  student.eval()

  # 새 영상 프레임 입력
  test_img = torch.randn(1, 3, 224, 224, device=DEVICE)

  with torch.no_grad():
    # 1) Student 혼자서 픽셀별 512차원 지문 추출 -> (1, 512, 112, 112)
    pixel_embeds = student(test_img)

    # 2) 미리 텍스트로 뽑아둔 단어 임베딩(예: "person", "car", "kickboard" 3개 단어)과 단순 행렬 곱셈!
    # text_embeds shape: (3, 512) -> 사전에 텍스트만 1번 변환해 저장해 둔 가벼운 숫자 배열
    dummy_text_embeds = F.normalize(torch.randn(3, 512, device=DEVICE), dim=1)

    # 픽셀별 지문(512)과 단어 지문(3, 512)의 내적 -> 어떤 단어와 가장 닮았는지 즉시 계산!
    # 결과 shape: (1, 3, 112, 112)
    similarity_map = torch.einsum("bchw,nc->bnhw", pixel_embeds, dummy_text_embeds)
    pred_names = similarity_map.argmax(dim=1)  # 픽셀마다 가장 일치하는 단어 번호 부여!

  print(f"Student 단독 추론 완료! 픽셀별 이름표 지도 shape: {pred_names.shape}")
