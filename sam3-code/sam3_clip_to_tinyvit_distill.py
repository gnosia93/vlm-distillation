"""

원하시는 진짜 아키텍처 (SAM + CLIP 듀얼 증류)

실무와 최신 논문(예: MobileSAM + CLIP, MaskCLIP, ODISE 경량화 버전)에서 쓰는 정석 구조는 다음과 같습니다.

1. Student 모델의 두 가지 출력 (Dual-Head)

Student(TinyViT 백본) 하나가 이미지를 한 번 읽고 두 가지를 동시에 뱉어냅니다.
• Head A (SAM 제자 - 공간/경계선 담당): 이미지 속 물체들의 마스크(이진 영역 지도 N개)를 뽑아냅니다. ((Batch, N, H, W))
• Head B (CLIP 제자 - 의미/이름표 담당): 각 마스크 영역이 무엇인지 나타내는 512차원 의미 지문 N개를 뽑아냅니다. ((Batch, N, 512))

2. 두 선생님으로부터의 증류(Distillation) 학습

• SAM Teacher → Head A 증류: SAM이 뽑아준 칼같은 정답 마스크(t_masks)와 Student가 예측한 마스크(s_masks)의 모양이 똑같아지도록 학습합니다. (BCE Loss + Dice Loss)
• CLIP Teacher → Head B 증류: SAM 마스크로 오려낸 물체 이미지를 CLIP에 넣어서 얻은 정답 지문(t_clip_embeds)과 Student가 뽑은 지문(s_obj_embeds)의 코사인 유사도가 1.0이 되도록 학습합니다. (Cosine Distillation Loss)

3. 실제 추론(Inference) 시 동작 순서 (선생님 둘 다 퇴근!)

1. 새 이미지 입력 → Student 혼자 실행
2. 1단계 (세그먼트): Head A가 이미지에서 물체 덩어리(마스크 N개)를 깔끔하게 오려냄
3. 2단계 (라벨링): Head B가 오려낸 각 마스크의 512차원 지문을 미리 저장해 둔 텍스트 지문("사람", "차", "킥보드" 등)과 내적해서 마스크 단위로 깔끔하게 이름표 부여! (아까처럼 픽셀마다 지저분하게 노이즈가 생기지 않음)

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
