# 2026-12-16 두 GPU 서버 복원

GitHub에는 서버별 장면·생성 코드·도킹 조건·시연 판정 기록과 복원 도구가 있다. Hugging Face의 같은 프로젝트에는 GR00T 학습 입력(Parquet와 세 카메라 영상), 구간별 변환 기록, 두 정책의 학습 텐서가 있다. 서버 A는 추출·부품 조작·학습, B는 뚜껑·벽 닦기 수집에 사용했다. 각 서버의 receipt에 공개 파일 크기·SHA-256·고정 커밋과 배치별 시도·합격 수가 있다.

[공개 복원 파일](https://huggingface.co/datasets/HYHero/ecm2027-seed13/tree/augmentation-seed-006/recovery/2026-12-16) · [스킬별 3,400개 수집 계획과 참고 문헌](../../augmentation-seed006/PROGRESS_2026-12-16.ko.md) · [이번 배치의 목표와 중단 기준](../../augmentation-seed006/production_round2/실행계획.md)

## 새 서버에서

앞으로 할당되는 GPU 인스턴스는 한 번에 한 대다. 아래 B 복원으로 벽 수집을 시작하고, 같은 인스턴스에서 저수량 스킬 수집·SkillGen 비교·GR00T 학습 순으로 GPU를 배정한다. 아래 A/B는 과거 백업 역할이다. [단일 서버 운영 순서](../../augmentation-seed006/parallel_campaign/ROLE_PLAN.ko.md)

기존 작업 파일이 없는 Linux x86_64 서버에서 실행한다. 원래 환경은 RTX 5090, Python 3.12, CPU PhysX를 사용했다. 호스트에 NVIDIA 드라이버·Vulkan, git-lfs, ffmpeg, uv, tmux가 필요하다. A는 가중치와 캐시까지 들어갈 디스크 공간과 Cosmos-Reason2-2B 접근 권한이 필요하다. 공개 복원 아카이브는 계정 없이 받을 수 있다. A에서 공식 Cosmos 모델을 처음 받을 때만 승인된 계정의 읽기 인증을 사용한다.

```bash
mkdir -p /workspace/hero
git clone https://github.com/YWhero/sgeai_1213.git /workspace/hero/.restore-tools
bash /workspace/hero/.restore-tools/recovery/dec16/restore.sh B
```

학습 서버를 복원하려면 마지막 인자를 A로 바꾼다. 스크립트는 공식 환경, seed_006, 해당 서버의 설정, 최종 수집 결과, 변환된 데이터 순으로 준비한다. A에서는 고정된 GR00T N1.7 기초 모델을 받고 정책별로 학습된 텐서를 결합해 두 개의 500스텝 체크포인트를 재구성한다. 원래 설치 버전과 서버별 공개 파일 목록은 ZIP의 `recovery-revisions.json`과 receipt에서 확인할 수 있다. 복원 마지막에 시연별 Parquet와 세 카메라 파일을 확인한다.

## 복원 후 작업 위치

복원 후 기본 수집은 Isaac Lab Mimic으로 진행한다. 벽 사이 이동이나 뚜껑 손잡이 회수에서 충돌이 반복되면 해당 전환만 SkillGen으로 비교한다. [새 서버의 SkillGen 적용 순서와 채택 기준](../../augmentation-seed006/SkillGen-새서버-적용계획.md)

새 세 벽 수집은 `diverse_campaign/collect.py`의 `wipe_left_back_right` 작업으로 실행한다. 기존 완료 폴더와 구별되는 새 출력 태그를 사용한다. 한 번 도킹 전 상태를 복원한 뒤 왼쪽에서 뒤쪽으로 바로 이어서 움직이고, 스펀지를 든 팔 올리기·베이스 재도킹·최소 75스텝 정지를 거쳐 오른쪽 벽으로 진행한다. 면 사이에 리셋하지 않는다.

`diverse_campaign/wall_faces/<배치>/case_*.h5`는 한 실행의 기록이다. `wall_trace`에는 세 면 사이의 차체·스펀지 자세와 액션도 들어 있다. 합격한 조작만 `faces/{left,back,right}/data/demo_0`에 저장된다. 메타데이터의 `rollout_id`, 배치, 조건과 원본 프레임 범위로 클립의 관계를 추적한다. 학습 시에는 각 면의 그룹 안에서만 행동 청크를 만들고 세 면을 같은 분할에 둔다. 세 벽 전체 합격 수는 기존 case JSON의 `accepted`로 집계한다. 이 HDF5는 면별 학습용 원본이며 GR00T 변환기는 별도 단계다.

| 용도 | /workspace/hero 아래 위치 |
|---|---|
| 시뮬레이터와 공식 코드 | repo/ |
| 연속 13/13 기준 시연 | seed_full/validated/seed_006/ |
| 배치별 도킹 표본, 목표, 실행 결과 | augmentation/seed006_pilot/production_round2/ |
| 학습·검증 분리 데이터와 원본 대응표 | training/datasets/ |
| 추출·스펀지 독립 정책 | training/runs/*_baseline500/checkpoint-500/ |

완료된 배치는 각 작업의 `done.json`에 합격 수와 시도 수를 남긴다. 목표 수와 실제 수가 다를 수 있다. 세 벽 연속 닦기는 이번 배치의 두 조건에서 총 16번 시도해 합격 0건이었다. 후속 배치는 이 조건의 접촉·이동 폭을 개선하고 새 표본과 출력 경로를 지정해 진행한다. 정책의 실제 시뮬레이터 성공률 평가는 별도 작업이다.

이번 배치에서 학습용 173개와 검증용 6개가 합격했다. A는 학습용 120개(기존 부품 추출 50, 트레이 배치 30, 새 부품 집기 20, 설치 20), B는 학습용 53개(뚜껑 열기 13, 앞벽 닦기 20, 뚜껑 닫기 20)와 검증용 6개다. 원래 두 모델은 이 배치보다 앞서 각각 28개 추출 시연과 300개 스펀지 시연으로 학습했다. 공개 복원 표현에서 재구성한 1,030개 텐서를 각 정책의 원래 500스텝 체크포인트와 비교해 모두 값이 같음을 확인했다.

원본 HDF5가 필요할 때는 역할별 `*-raw.json`의 프로젝트·리비전·경로를 조합해 해당 파일만 내려받고 SHA-256을 비교한다. 목록은 백업 도중의 조회 결과다. 최종 보존 상태와 학습 데이터는 고정 receipt의 묶음을 기준으로 확인한다. 원본 백업 및 공간 정리, archive 재개에는 쓰기 권한이 따로 필요하다.
